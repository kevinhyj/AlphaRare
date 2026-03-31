#!/usr/bin/env python3
"""
训练AF3 GNN模型，使用5-fold交叉验证
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from scipy.stats import spearmanr, pearsonr
from pathlib import Path
import json
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt

from gnn_models import AF3_GNN, count_parameters

# 随机种子
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class GraphDataset(Dataset):
    """图数据集"""
    def __init__(self, graph_data_list, indices):
        """
        Args:
            graph_data_list: 完整的图数据列表
            indices: 用于此dataset的索引
        """
        self.graphs = [graph_data_list[i] for i in indices]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        node_features = torch.FloatTensor(graph['node_features'])
        edge_features = torch.FloatTensor(graph['edge_features'])
        label = torch.FloatTensor([graph['label']])

        return node_features, edge_features, label


def collate_fn(batch):
    """
    自定义collate函数，处理不同大小的图

    使用padding到batch内最大尺寸
    """
    node_features_list = [item[0] for item in batch]
    edge_features_list = [item[1] for item in batch]
    labels = torch.stack([item[2] for item in batch])

    # 找到最大节点数
    max_num_nodes = max([nf.shape[0] for nf in node_features_list])

    # Padding
    padded_nodes = []
    padded_edges = []

    for node_feat, edge_feat in zip(node_features_list, edge_features_list):
        num_nodes = node_feat.shape[0]
        node_dim = node_feat.shape[1]
        edge_dim = edge_feat.shape[2]

        # Padding节点特征
        padded_node = torch.zeros(max_num_nodes, node_dim)
        padded_node[:num_nodes, :] = node_feat
        padded_nodes.append(padded_node)

        # Padding边特征
        padded_edge = torch.zeros(max_num_nodes, max_num_nodes, edge_dim)
        padded_edge[:num_nodes, :num_nodes, :] = edge_feat
        padded_edges.append(padded_edge)

    padded_nodes = torch.stack(padded_nodes)
    padded_edges = torch.stack(padded_edges)

    return padded_nodes, padded_edges, labels


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    predictions = []
    targets = []

    for node_feat, edge_feat, labels in dataloader:
        node_feat = node_feat.to(device)
        edge_feat = edge_feat.to(device)
        labels = labels.to(device)

        # 前向传播
        optimizer.zero_grad()
        output = model(node_feat, edge_feat)
        loss = criterion(output, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        predictions.append(output.detach().cpu().numpy())
        targets.append(labels.cpu().numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    avg_loss = total_loss / len(targets)
    spearman = spearmanr(predictions, targets)[0]
    pearson = pearsonr(predictions.flatten(), targets.flatten())[0]

    return avg_loss, spearman, pearson


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for node_feat, edge_feat, labels in dataloader:
            node_feat = node_feat.to(device)
            edge_feat = edge_feat.to(device)
            labels = labels.to(device)

            output = model(node_feat, edge_feat)
            loss = criterion(output, labels)

            total_loss += loss.item() * len(labels)
            predictions.append(output.cpu().numpy())
            targets.append(labels.cpu().numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    avg_loss = total_loss / len(targets)
    spearman = spearmanr(predictions, targets)[0]
    pearson = pearsonr(predictions.flatten(), targets.flatten())[0]

    return avg_loss, spearman, pearson, predictions


def train_with_cv(model_class, model_name, graph_data_list, model_params,
                  n_splits=5, n_epochs=200, batch_size=4, learning_rate=0.0005,
                  weight_decay=1e-4, patience=30, output_dir='.'):
    """
    使用交叉验证训练GNN模型

    Args:
        model_class: 模型类
        model_name: 模型名称
        graph_data_list: 图数据列表
        model_params: 模型参数
        n_splits: 交叉验证折数
        n_epochs: 最大训练轮数
        batch_size: 批大小
        learning_rate: 学习率
        weight_decay: L2正则化
        patience: 早停耐心值
        output_dir: 输出目录
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # 交叉验证
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    fold_results = []
    all_train_metrics = []
    all_val_metrics = []

    indices = np.arange(len(graph_data_list))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(indices)):
        print(f"\n{'='*70}")
        print(f"Fold {fold + 1}/{n_splits}")
        print(f"{'='*70}")

        # 准备数据
        train_dataset = GraphDataset(graph_data_list, train_idx)
        val_dataset = GraphDataset(graph_data_list, val_idx)

        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                 shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size,
                               shuffle=False, collate_fn=collate_fn)

        # 创建模型
        model = model_class(**model_params).to(device)

        if fold == 0:
            print(f"\n模型参数量: {count_parameters(model):,}")

        # 优化器和损失函数
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        # 训练
        best_val_spearman = -np.inf
        best_epoch = 0
        patience_counter = 0

        train_losses = []
        train_spearmans = []
        val_losses = []
        val_spearmans = []

        for epoch in range(n_epochs):
            # 训练
            train_loss, train_spearman, train_pearson = train_epoch(
                model, train_loader, criterion, optimizer, device
            )

            # 验证
            val_loss, val_spearman, val_pearson, _ = evaluate(
                model, val_loader, criterion, device
            )

            train_losses.append(train_loss)
            train_spearmans.append(train_spearman)
            val_losses.append(val_loss)
            val_spearmans.append(val_spearman)

            # 早停
            if val_spearman > best_val_spearman:
                best_val_spearman = val_spearman
                best_epoch = epoch
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(), output_dir / f'{model_name}_fold{fold+1}_best.pth')
            else:
                patience_counter += 1

            if (epoch + 1) % 20 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f}, Spearman: {train_spearman:.3f} | "
                      f"Val Loss: {val_loss:.4f}, Spearman: {val_spearman:.3f}")

            if patience_counter >= patience:
                print(f"\n早停于 epoch {epoch+1} (最佳: epoch {best_epoch+1})")
                break

        # 加载最佳模型并评估
        model.load_state_dict(torch.load(output_dir / f'{model_name}_fold{fold+1}_best.pth'))
        train_loss, train_spearman, train_pearson, _ = evaluate(
            model, train_loader, criterion, device
        )
        val_loss, val_spearman, val_pearson, _ = evaluate(
            model, val_loader, criterion, device
        )

        print(f"\nFold {fold+1} 最终结果:")
        print(f"  训练集 - Spearman: {train_spearman:.3f}, Pearson: {train_pearson:.3f}")
        print(f"  验证集 - Spearman: {val_spearman:.3f}, Pearson: {val_pearson:.3f}")

        fold_results.append({
            'fold': fold + 1,
            'train_spearman': train_spearman,
            'train_pearson': train_pearson,
            'val_spearman': val_spearman,
            'val_pearson': val_pearson,
            'best_epoch': best_epoch + 1
        })

        all_train_metrics.append({
            'losses': train_losses,
            'spearmans': train_spearmans
        })
        all_val_metrics.append({
            'losses': val_losses,
            'spearmans': val_spearmans
        })

    # 汇总结果
    print(f"\n{'='*70}")
    print(f"{model_name} - 交叉验证汇总")
    print(f"{'='*70}")

    train_spearmans = [r['train_spearman'] for r in fold_results]
    val_spearmans = [r['val_spearman'] for r in fold_results]

    print(f"训练集 Spearman: {np.mean(train_spearmans):.3f} ± {np.std(train_spearmans):.3f}")
    print(f"验证集 Spearman: {np.mean(val_spearmans):.3f} ± {np.std(val_spearmans):.3f}")

    # 保存结果
    results = {
        'model_name': model_name,
        'model_params': model_params,
        'training_params': {
            'n_epochs': n_epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'weight_decay': weight_decay,
            'patience': patience
        },
        'fold_results': fold_results,
        'summary': {
            'train_mean': float(np.mean(train_spearmans)),
            'train_std': float(np.std(train_spearmans)),
            'val_mean': float(np.mean(val_spearmans)),
            'val_std': float(np.std(val_spearmans))
        }
    }

    with open(output_dir / f'{model_name}_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # 绘制学习曲线
    plot_learning_curves(all_train_metrics, all_val_metrics, model_name, output_dir)

    return results


def plot_learning_curves(train_metrics, val_metrics, model_name, output_dir):
    """绘制学习曲线"""
    n_folds = len(train_metrics)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss曲线
    for i in range(n_folds):
        axes[0].plot(train_metrics[i]['losses'], alpha=0.3, color='blue')
        axes[0].plot(val_metrics[i]['losses'], alpha=0.3, color='orange')

    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{model_name} - Loss')
    axes[0].legend(['Train', 'Val'])
    axes[0].grid(True, alpha=0.3)

    # Spearman曲线
    for i in range(n_folds):
        axes[1].plot(train_metrics[i]['spearmans'], alpha=0.3, color='blue')
        axes[1].plot(val_metrics[i]['spearmans'], alpha=0.3, color='orange')

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Spearman Correlation')
    axes[1].set_title(f'{model_name} - Spearman')
    axes[1].legend(['Train', 'Val'])
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'{model_name}_learning_curves.png', dpi=150)
    plt.close()


def main():
    print("=" * 70)
    print("训练AF3 GNN模型")
    print("=" * 70)

    # 加载图数据
    print("\n=== 加载图数据 ===")
    with open('data/af3_graph_data.pkl', 'rb') as f:
        graph_data_list = pickle.load(f)

    print(f"加载了 {len(graph_data_list)} 个图")

    # 输出目录
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)

    # ========== 1-Layer GNN ==========
    print("\n" + "=" * 70)
    print("训练 1-Layer GNN")
    print("=" * 70)

    gnn1_params = {
        'node_dim': 384,
        'edge_dim': 128,
        'hidden_dim': 256,
        'num_gnn_layers': 1,
        'dropout': 0.4,
        'mlp_dims': [128, 64]
    }

    gnn1_results = train_with_cv(
        model_class=AF3_GNN,
        model_name='AF3_GNN_1Layer',
        graph_data_list=graph_data_list,
        model_params=gnn1_params,
        n_splits=5,
        n_epochs=200,
        batch_size=4,
        learning_rate=0.0005,
        weight_decay=1e-4,
        patience=30,
        output_dir=output_dir
    )

    # ========== 2-Layer GNN ==========
    print("\n" + "=" * 70)
    print("训练 2-Layer GNN")
    print("=" * 70)

    gnn2_params = {
        'node_dim': 384,
        'edge_dim': 128,
        'hidden_dim': 256,
        'num_gnn_layers': 2,
        'dropout': 0.4,
        'mlp_dims': [128, 64]
    }

    gnn2_results = train_with_cv(
        model_class=AF3_GNN,
        model_name='AF3_GNN_2Layer',
        graph_data_list=graph_data_list,
        model_params=gnn2_params,
        n_splits=5,
        n_epochs=200,
        batch_size=4,
        learning_rate=0.0005,
        weight_decay=1e-4,
        patience=30,
        output_dir=output_dir
    )

    # ========== 对比结果 ==========
    print("\n" + "=" * 70)
    print("模型对比")
    print("=" * 70)

    comparison = pd.DataFrame([
        {
            'Model': '1-Layer GNN',
            'Parameters': f"{419971:,}",
            'Train Spearman': f"{gnn1_results['summary']['train_mean']:.3f} ± {gnn1_results['summary']['train_std']:.3f}",
            'Val Spearman': f"{gnn1_results['summary']['val_mean']:.3f} ± {gnn1_results['summary']['val_std']:.3f}"
        },
        {
            'Model': '2-Layer GNN',
            'Parameters': f"{666884:,}",
            'Train Spearman': f"{gnn2_results['summary']['train_mean']:.3f} ± {gnn2_results['summary']['train_std']:.3f}",
            'Val Spearman': f"{gnn2_results['summary']['val_mean']:.3f} ± {gnn2_results['summary']['val_std']:.3f}"
        }
    ])

    print(comparison.to_string(index=False))

    comparison.to_csv(output_dir / 'model_comparison.csv', index=False)

    print("\n" + "=" * 70)
    print("训练完成！")
    print(f"结果已保存到 {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
