"""
优化GNN模型训练脚本

支持：
1. Top-K稀疏图（K=8,12,16,24）
2. ESM2 Scalar Mix（可学习层加权）
3. 完整图 vs 稀疏图对比
4. 单层 vs 多层ESM2对比

作者：Claude Code
日期：2025-11-11
"""

import numpy as np
import pandas as pd
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from pathlib import Path
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from optimized_gnn_models import OptimizedGNN


class GraphDataset(Dataset):
    """图数据集"""
    def __init__(self, graph_data_list):
        self.graphs = graph_data_list

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]

        node_features = torch.FloatTensor(graph['node_features'])
        label = torch.FloatTensor([graph['label']])

        # 处理边数据
        if graph['edge_index'] is not None:
            # 稀疏图
            edge_index = torch.LongTensor(graph['edge_index'])
            edge_features = torch.FloatTensor(graph['edge_features'])
        else:
            # 完整图：需要展平
            seq_len = graph['seq_len']
            edge_feat_full = graph['edge_features']  # (seq_len, seq_len, 128)

            # 创建完整边索引
            src = np.repeat(np.arange(seq_len), seq_len)
            tgt = np.tile(np.arange(seq_len), seq_len)
            edge_index = torch.LongTensor(np.stack([src, tgt]))

            # 展平边特征
            edge_features = torch.FloatTensor(edge_feat_full.reshape(-1, 128))

        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_features': edge_features,
            'label': label,
            'name': graph['name']
        }


def collate_fn(batch):
    """批处理函数 - 支持变长序列padding"""
    # 找到batch中最大的序列长度和边数
    max_seq_len = max(item['node_features'].shape[0] for item in batch)
    max_num_edges = max(item['edge_index'].shape[1] for item in batch)

    batch_size = len(batch)
    node_dim = batch[0]['node_features'].shape[-1]
    edge_dim = batch[0]['edge_features'].shape[-1]

    # 初始化padded张量
    # 对于多层ESM2，node_features是3D: (seq_len, num_layers, 1280)
    if len(batch[0]['node_features'].shape) == 3:
        num_layers = batch[0]['node_features'].shape[1]
        padded_nodes = torch.zeros(batch_size, max_seq_len, num_layers, node_dim)
    else:
        # 单层ESM2，node_features是2D: (seq_len, 1280)
        padded_nodes = torch.zeros(batch_size, max_seq_len, node_dim)

    padded_edge_index = torch.zeros(batch_size, 2, max_num_edges, dtype=torch.long)
    padded_edge_features = torch.zeros(batch_size, max_num_edges, edge_dim)
    seq_lengths = []
    num_edges_list = []

    # 填充每个样本
    for i, item in enumerate(batch):
        seq_len = item['node_features'].shape[0]
        num_edges = item['edge_index'].shape[1]

        seq_lengths.append(seq_len)
        num_edges_list.append(num_edges)

        # Padding node features
        if len(item['node_features'].shape) == 3:
            padded_nodes[i, :seq_len, :, :] = item['node_features']
        else:
            padded_nodes[i, :seq_len, :] = item['node_features']

        # Padding edge data
        padded_edge_index[i, :, :num_edges] = item['edge_index']
        padded_edge_features[i, :num_edges, :] = item['edge_features']

    return {
        'node_features': padded_nodes,
        'edge_index': padded_edge_index,
        'edge_features': padded_edge_features,
        'seq_lengths': torch.LongTensor(seq_lengths),
        'num_edges': torch.LongTensor(num_edges_list),
        'labels': torch.cat([item['label'] for item in batch]),
        'names': [item['name'] for item in batch]
    }


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0

    for batch in dataloader:
        node_features = batch['node_features'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_features = batch['edge_features'].to(device)
        num_edges = batch['num_edges'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """评估模型"""
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            node_features = batch['node_features'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_features = batch['edge_features'].to(device)
            num_edges = batch['num_edges'].to(device)
            labels = batch['labels']

            predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 计算Spearman相关系数
    rho, _ = spearmanr(all_predictions, all_labels)

    return rho, all_predictions, all_labels


def train_with_cross_validation(
    data_path,
    output_dir,
    use_scalar_mix=True,
    num_esm2_layers=8,
    hidden_dim=256,
    num_gnn_layers=2,
    dropout=0.3,
    batch_size=8,
    num_epochs=150,
    lr=0.001,
    patience=30,
    device='cuda'
):
    """
    使用5折交叉验证训练模型

    Args:
        data_path: 图数据pkl文件路径
        output_dir: 输出目录
        use_scalar_mix: 是否使用Scalar Mix
        num_esm2_layers: ESM2层数（仅当use_scalar_mix=True时有效）
        ...

    Returns:
        results_dict: 包含所有fold结果的字典
    """
    print(f"\n{'='*70}")
    print(f"训练配置: {Path(data_path).name}")
    print(f"{'='*70}")
    print(f"Scalar Mix: {use_scalar_mix}")
    print(f"ESM2 Layers: {num_esm2_layers if use_scalar_mix else '单层(32)'}")
    print(f"Hidden Dim: {hidden_dim}")
    print(f"GNN Layers: {num_gnn_layers}")
    print(f"Dropout: {dropout}")
    print(f"Batch Size: {batch_size}")
    print(f"Learning Rate: {lr}")
    print(f"Max Epochs: {num_epochs}")
    print(f"Early Stop Patience: {patience}")

    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据
    print(f"\n加载数据: {data_path}")
    with open(data_path, 'rb') as f:
        graph_data_list = pickle.load(f)

    print(f"  样本数: {len(graph_data_list)}")

    # 检查数据格式
    example = graph_data_list[0]
    is_multilayer = (len(example['node_features'].shape) == 3)
    is_sparse = (example['edge_index'] is not None)

    print(f"  多层ESM2: {is_multilayer}")
    print(f"  稀疏图: {is_sparse}")
    if is_sparse:
        avg_edges = np.mean([g['num_edges'] for g in graph_data_list])
        avg_sparsity = np.mean([g['sparsity'] for g in graph_data_list])
        print(f"  平均边数: {avg_edges:.1f}")
        print(f"  平均稀疏度: {avg_sparsity:.2%}")

    # 5折交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    fold_results = []
    fold_histories = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(graph_data_list), 1):
        print(f"\n{'='*70}")
        print(f"Fold {fold}/5")
        print(f"{'='*70}")

        # 准备数据
        train_graphs = [graph_data_list[i] for i in train_idx]
        val_graphs = [graph_data_list[i] for i in val_idx]

        train_dataset = GraphDataset(train_graphs)
        val_dataset = GraphDataset(val_graphs)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        # 创建模型
        model = OptimizedGNN(
            num_esm2_layers=num_esm2_layers if is_multilayer else 1,
            esm2_dim=1280,
            edge_dim=128,
            hidden_dim=hidden_dim,
            num_gnn_layers=num_gnn_layers,
            dropout=dropout,
            use_scalar_mix=use_scalar_mix and is_multilayer
        ).to(device)

        num_params = sum(p.numel() for p in model.parameters())
        print(f"模型参数量: {num_params:,}")

        # 优化器和损失函数
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        criterion = nn.MSELoss()

        # 训练循环
        best_val_rho = -np.inf
        best_epoch = 0
        patience_counter = 0

        train_losses = []
        val_rhos = []

        for epoch in range(num_epochs):
            # 训练
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

            # 验证
            val_rho, _, _ = evaluate(model, val_loader, device)

            train_losses.append(train_loss)
            val_rhos.append(val_rho)

            # 打印进度
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Val Rho: {val_rho:.4f}")

            # 早停检查
            if val_rho > best_val_rho:
                best_val_rho = val_rho
                best_epoch = epoch + 1
                patience_counter = 0

                # 保存最佳模型
                torch.save(model.state_dict(), output_dir / f'fold{fold}_best.pth')
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"早停 at epoch {epoch+1}")
                break

        print(f"\nFold {fold} 最佳结果:")
        print(f"  Best Epoch: {best_epoch}")
        print(f"  Best Val Rho: {best_val_rho:.4f}")

        # 加载最佳模型进行最终评估
        model.load_state_dict(torch.load(output_dir / f'fold{fold}_best.pth'))
        final_val_rho, val_preds, val_labels = evaluate(model, val_loader, device)

        # 保存结果
        fold_results.append({
            'fold': fold,
            'best_epoch': best_epoch,
            'val_rho': final_val_rho,
            'val_predictions': val_preds,
            'val_labels': val_labels
        })

        fold_histories.append({
            'fold': fold,
            'train_losses': train_losses,
            'val_rhos': val_rhos
        })

        # 如果使用Scalar Mix，打印学习到的层权重
        if use_scalar_mix and is_multilayer:
            layer_weights = model.scalar_mix.get_layer_weights()
            print(f"\nScalar Mix 层权重:")
            for i, w in enumerate(layer_weights):
                print(f"  Layer {25+i}: {w:.4f}")

    # 汇总结果
    val_rhos = [r['val_rho'] for r in fold_results]
    mean_rho = np.mean(val_rhos)
    std_rho = np.std(val_rhos)

    print(f"\n{'='*70}")
    print(f"5折交叉验证最终结果")
    print(f"{'='*70}")
    print(f"Mean Val Rho: {mean_rho:.4f} ± {std_rho:.4f}")
    print(f"Best Val Rho: {max(val_rhos):.4f}")
    print(f"Worst Val Rho: {min(val_rhos):.4f}")

    # 保存结果
    results_dict = {
        'config': {
            'data_path': str(data_path),
            'use_scalar_mix': use_scalar_mix,
            'num_esm2_layers': num_esm2_layers,
            'is_multilayer': is_multilayer,
            'is_sparse': is_sparse,
            'hidden_dim': hidden_dim,
            'num_gnn_layers': num_gnn_layers,
            'dropout': dropout,
            'batch_size': batch_size,
            'lr': lr,
            'num_params': num_params
        },
        'mean_val_rho': mean_rho,
        'std_val_rho': std_rho,
        'fold_results': fold_results,
        'fold_histories': fold_histories
    }

    # 保存JSON
    with open(output_dir / 'results.json', 'w') as f:
        # 移除numpy数组（无法JSON序列化）
        results_json = {
            'config': results_dict['config'],
            'mean_val_rho': mean_rho,
            'std_val_rho': std_rho,
            'fold_rhos': val_rhos
        }
        json.dump(results_json, f, indent=2)

    # 保存完整结果（包含predictions）
    with open(output_dir / 'results_full.pkl', 'wb') as f:
        pickle.dump(results_dict, f)

    # 绘制学习曲线
    plot_learning_curves(fold_histories, output_dir / 'learning_curves.png')

    return results_dict


def plot_learning_curves(fold_histories, save_path):
    """绘制学习曲线"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, history in enumerate(fold_histories):
        ax = axes[i]

        epochs = range(1, len(history['train_losses']) + 1)

        ax2 = ax.twinx()

        # 训练损失（左轴）
        ax.plot(epochs, history['train_losses'], 'b-', label='Train Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Train Loss', color='b')
        ax.tick_params(axis='y', labelcolor='b')

        # 验证Rho（右轴）
        ax2.plot(epochs, history['val_rhos'], 'r-', label='Val Rho')
        ax2.set_ylabel('Val Rho', color='r')
        ax2.tick_params(axis='y', labelcolor='r')

        ax.set_title(f"Fold {history['fold']}")
        ax.grid(True, alpha=0.3)

    # 最后一个子图放总结
    axes[5].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n学习曲线已保存: {save_path}")


def main():
    """
    运行所有实验
    """
    # 设置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    data_base = Path('data')
    results_base = Path('results/optimized_experiments')
    results_base.mkdir(parents=True, exist_ok=True)

    # 实验配置
    experiments = [
        # ===== 基线：完整图 =====
        {
            'name': '单层ESM2 + 完整图',
            'data_file': 'single_layer_full_graph.pkl',
            'use_scalar_mix': False,
            'output_dir': 'single_layer_full'
        },
        {
            'name': '多层ESM2 + 完整图（无ScalarMix）',
            'data_file': 'multilayer_full_graph.pkl',
            'use_scalar_mix': False,
            'output_dir': 'multilayer_full_no_mix'
        },
        {
            'name': '多层ESM2 + 完整图（ScalarMix）',
            'data_file': 'multilayer_full_graph.pkl',
            'use_scalar_mix': True,
            'output_dir': 'multilayer_full_with_mix'
        },

        # ===== Top-K稀疏图实验 =====
        # 单层ESM2
        {
            'name': '单层ESM2 + TopK=8',
            'data_file': 'single_layer_topk8_graph.pkl',
            'use_scalar_mix': False,
            'output_dir': 'single_layer_topk8'
        },
        {
            'name': '单层ESM2 + TopK=12',
            'data_file': 'single_layer_topk12_graph.pkl',
            'use_scalar_mix': False,
            'output_dir': 'single_layer_topk12'
        },
        {
            'name': '单层ESM2 + TopK=16',
            'data_file': 'single_layer_topk16_graph.pkl',
            'use_scalar_mix': False,
            'output_dir': 'single_layer_topk16'
        },
        {
            'name': '单层ESM2 + TopK=24',
            'data_file': 'single_layer_topk24_graph.pkl',
            'use_scalar_mix': False,
            'output_dir': 'single_layer_topk24'
        },

        # 多层ESM2 + ScalarMix
        {
            'name': '多层ESM2 + ScalarMix + TopK=8',
            'data_file': 'multilayer_topk8_graph.pkl',
            'use_scalar_mix': True,
            'output_dir': 'multilayer_topk8_mix'
        },
        {
            'name': '多层ESM2 + ScalarMix + TopK=12',
            'data_file': 'multilayer_topk12_graph.pkl',
            'use_scalar_mix': True,
            'output_dir': 'multilayer_topk12_mix'
        },
        {
            'name': '多层ESM2 + ScalarMix + TopK=16',
            'data_file': 'multilayer_topk16_graph.pkl',
            'use_scalar_mix': True,
            'output_dir': 'multilayer_topk16_mix'
        },
        {
            'name': '多层ESM2 + ScalarMix + TopK=24',
            'data_file': 'multilayer_topk24_graph.pkl',
            'use_scalar_mix': True,
            'output_dir': 'multilayer_topk24_mix'
        },
    ]

    # 运行所有实验
    all_results = []

    for exp in experiments:
        print(f"\n\n{'#'*70}")
        print(f"# {exp['name']}")
        print(f"{'#'*70}\n")

        data_path = data_base / exp['data_file']
        output_dir = results_base / exp['output_dir']

        try:
            results = train_with_cross_validation(
                data_path=data_path,
                output_dir=output_dir,
                use_scalar_mix=exp['use_scalar_mix'],
                num_esm2_layers=8,
                hidden_dim=256,
                num_gnn_layers=2,
                dropout=0.3,
                batch_size=8,
                num_epochs=150,
                lr=0.001,
                patience=30,
                device=device
            )

            all_results.append({
                'name': exp['name'],
                'mean_val_rho': results['mean_val_rho'],
                'std_val_rho': results['std_val_rho']
            })

        except Exception as e:
            print(f"错误: {exp['name']}: {e}")
            continue

    # 汇总所有结果
    print(f"\n\n{'='*70}")
    print("所有实验结果汇总")
    print(f"{'='*70}\n")

    df_summary = pd.DataFrame(all_results)
    df_summary = df_summary.sort_values('mean_val_rho', ascending=False)

    print(df_summary.to_string(index=False))

    # 保存汇总结果
    df_summary.to_csv(results_base / 'all_experiments_summary.csv', index=False)
    print(f"\n汇总结果已保存: {results_base / 'all_experiments_summary.csv'}")


if __name__ == '__main__':
    main()
