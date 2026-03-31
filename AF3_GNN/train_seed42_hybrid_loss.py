"""
使用混合损失函数训练模型 (MSE + Ranking Loss)
解决预测值压缩问题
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
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from optimized_gnn_models import OptimizedGNN
from ranking_losses import HybridLoss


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
        edge_index = torch.LongTensor(graph['edge_index'])
        edge_features = torch.FloatTensor(graph['edge_features'])

        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_features': edge_features,
            'label': label,
            'name': graph['name']
        }


def collate_fn(batch):
    """批处理函数"""
    max_seq_len = max(item['node_features'].shape[0] for item in batch)
    max_num_edges = max(item['edge_index'].shape[1] for item in batch)

    batch_size = len(batch)
    node_dim = batch[0]['node_features'].shape[-1]
    edge_dim = batch[0]['edge_features'].shape[-1]

    padded_nodes = torch.zeros(batch_size, max_seq_len, node_dim)
    padded_edge_index = torch.zeros(batch_size, 2, max_num_edges, dtype=torch.long)
    padded_edge_features = torch.zeros(batch_size, max_num_edges, edge_dim)
    num_edges_list = []

    for i, item in enumerate(batch):
        seq_len = item['node_features'].shape[0]
        num_edges = item['edge_index'].shape[1]

        padded_nodes[i, :seq_len] = item['node_features']
        padded_edge_index[i, :, :num_edges] = item['edge_index']
        padded_edge_features[i, :num_edges] = item['edge_features']
        num_edges_list.append(num_edges)

    labels = torch.cat([item['label'] for item in batch])
    num_edges_tensor = torch.LongTensor(num_edges_list)

    return {
        'node_features': padded_nodes,
        'edge_index': padded_edge_index,
        'edge_features': padded_edge_features,
        'labels': labels,
        'num_edges': num_edges_tensor
    }


def train_one_epoch(model, loader, optimizer, criterion, device):
    """训练一个epoch - 使用混合损失"""
    model.train()
    total_loss = 0
    total_mse = 0
    total_ranking = 0

    for batch in loader:
        node_features = batch['node_features'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_features = batch['edge_features'].to(device)
        labels = batch['labels'].to(device)
        num_edges = batch['num_edges'].to(device)

        optimizer.zero_grad()
        predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
        
        # 混合损失返回: (total_loss, mse_component, ranking_component)
        loss, mse_val, ranking_val = criterion(predictions, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_mse += mse_val
        total_ranking += ranking_val

    num_batches = len(loader)
    return total_loss / num_batches, total_mse / num_batches, total_ranking / num_batches


def evaluate(model, loader, device):
    """评估模型"""
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            node_features = batch['node_features'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_features = batch['edge_features'].to(device)
            num_edges = batch['num_edges'].to(device)
            labels = batch['labels']

            predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    rho, _ = spearmanr(all_predictions, all_labels)
    pred_range = all_predictions.max() - all_predictions.min()
    
    return rho, pred_range, all_predictions, all_labels


def train_fold(train_data, val_data, fold_idx, device, output_dir, loss_config):
    """训练单个fold"""
    print(f"\n{'='*80}")
    print(f"Fold {fold_idx}")
    print(f"{'='*80}")

    # 创建数据加载器
    train_dataset = GraphDataset(train_data)
    val_dataset = GraphDataset(val_data)

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_fn
    )

    # 创建模型
    model = OptimizedGNN(
        num_esm2_layers=1,
        esm2_dim=1280,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.3,
        use_scalar_mix=False
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    # 使用混合损失
    criterion = HybridLoss(**loss_config)
    
    print(f"\n损失函数配置:")
    print(f"  MSE权重: {loss_config['mse_weight']}")
    print(f"  Ranking权重: {loss_config['ranking_weight']}")
    print(f"  Margin: {loss_config['margin']}")
    print(f"  Diff threshold: {loss_config['diff_threshold']}")

    best_val_rho = -1
    patience_counter = 0
    patience = 30

    for epoch in range(150):
        train_loss, train_mse, train_ranking = train_one_epoch(model, train_loader, optimizer, criterion, device)
        train_rho, train_range, _, _ = evaluate(model, train_loader, device)
        val_rho, val_range, _, _ = evaluate(model, val_loader, device)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}: Loss={train_loss:.4f} (MSE={train_mse:.4f}, Rank={train_ranking:.4f}), "
                  f"Train Rho={train_rho:.4f} (Range={train_range:.3f}), "
                  f"Val Rho={val_rho:.4f} (Range={val_range:.3f})")

        # 保存最佳模型
        if val_rho > best_val_rho:
            best_val_rho = val_rho
            patience_counter = 0
            
            # 保存模型和配置
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'val_rho': val_rho,
                'val_range': val_range,
                'loss_config': loss_config,
                'epoch': epoch
            }
            model_path = output_dir / f'fold{fold_idx}_best.pth'
            torch.save(checkpoint, model_path)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    print(f"\nBest Val Rho: {best_val_rho:.4f}")

    return best_val_rho


def main():
    print("="*80)
    print("使用混合损失函数训练模型 (MSE + Ranking Loss)")
    print("解决预测值压缩问题")
    print("="*80)
    print()

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print()

    # 加载数据
    data_file = Path('data/single_layer_topk8_graph.pkl')
    print(f"加载数据: {data_file}")
    with open(data_file, 'rb') as f:
        all_data = pickle.load(f)
    print(f"总样本数: {len(all_data)}")
    
    # 查看真实活性值分布
    labels = [item['label'] for item in all_data]
    print(f"\n真实活性值分布:")
    print(f"  范围: [{min(labels):.4f}, {max(labels):.4f}]")
    print(f"  均值: {np.mean(labels):.4f} ± {np.std(labels):.4f}")
    print(f"  高活性样本 (>2.5): {sum(1 for x in labels if x > 2.5)} / {len(labels)}")
    print()

    # 损失函数配置
    loss_config = {
        'mse_weight': 0.3,        # MSE权重: 30%
        'ranking_weight': 0.7,    # Ranking权重: 70%
        'margin': 0.5,            # 排序间隔
        'diff_threshold': 0.5,    # 只对差异>0.5的样本对计算排序损失
        'use_listwise': False     # 使用成对排序而非ListNet
    }

    # 创建输出目录
    output_dir = Path('results/seed42_hybrid_loss_topk8')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"模型保存目录: {output_dir}")
    print()

    # 5-Fold交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    val_rhos = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(all_data), 1):
        train_data = [all_data[i] for i in train_idx]
        val_data = [all_data[i] for i in val_idx]

        val_rho = train_fold(train_data, val_data, fold_idx, device, output_dir, loss_config)
        val_rhos.append(val_rho)

    # 总结
    print("\n" + "="*80)
    print("5-Fold交叉验证结果")
    print("="*80)
    for i, rho in enumerate(val_rhos, 1):
        print(f"Fold {i}: Spearman = {rho:.4f}")
    print(f"\n平均:   Spearman = {np.mean(val_rhos):.4f} ± {np.std(val_rhos):.4f}")
    print("="*80)

    # 保存结果摘要
    summary = {
        'fold_spearman': val_rhos,
        'mean_spearman': np.mean(val_rhos),
        'std_spearman': np.std(val_rhos),
        'loss_config': loss_config
    }
    
    summary_file = output_dir / 'training_summary.pkl'
    with open(summary_file, 'wb') as f:
        pickle.dump(summary, f)
    print(f"\n✓ 训练摘要已保存到: {summary_file}")


if __name__ == "__main__":
    main()
