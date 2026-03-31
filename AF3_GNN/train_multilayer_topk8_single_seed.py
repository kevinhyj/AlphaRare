"""
多层ESM2 + Top-K=8 单种子训练脚本

用于8个种子的并行训练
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
import json
import argparse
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
    """批处理函数 - 支持变长序列padding"""
    max_seq_len = max(item['node_features'].shape[0] for item in batch)
    max_num_edges = max(item['edge_index'].shape[1] for item in batch)

    batch_size = len(batch)
    edge_dim = batch[0]['edge_features'].shape[-1]

    # 多层ESM2，node_features是3D: (seq_len, num_layers, 1280)
    num_layers = batch[0]['node_features'].shape[1]
    node_dim = batch[0]['node_features'].shape[2]
    padded_nodes = torch.zeros(batch_size, max_seq_len, num_layers, node_dim)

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
    """训练一个epoch"""
    model.train()
    total_loss = 0

    for batch in loader:
        node_features = batch['node_features'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_features = batch['edge_features'].to(device)
        labels = batch['labels'].to(device)
        num_edges = batch['num_edges'].to(device)

        optimizer.zero_grad()
        predictions = model(node_features, edge_index, edge_features, num_edges)
        loss = criterion(predictions.squeeze(), labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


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
            labels = batch['labels']
            num_edges = batch['num_edges'].to(device)

            predictions = model(node_features, edge_index, edge_features, num_edges)

            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.numpy())

    predictions = np.concatenate(all_predictions).flatten()
    labels = np.concatenate(all_labels).flatten()

    rho, _ = spearmanr(predictions, labels)
    return rho, predictions, labels


def train_single_seed(data_path, seed, gpu, output_dir):
    """训练单个种子"""
    print(f"\n{'='*60}")
    print(f"训练配置: Multilayer ESM2 + Top-K=8 + Scalar Mix")
    print(f"种子: {seed}, GPU: {gpu}")
    print(f"{'='*60}\n")

    # 设置随机种子
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # 设置设备
    device = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')

    # 加载数据
    print("加载数据...")
    with open(data_path, 'rb') as f:
        graph_list = pickle.load(f)

    print(f"总样本数: {len(graph_list)}")

    # 模型配置
    config = {
        'num_esm2_layers': 8,
        'esm2_dim': 1280,
        'edge_dim': 128,
        'hidden_dim': 256,
        'num_gnn_layers': 2,
        'dropout': 0.3,
        'use_scalar_mix': True
    }

    # 训练配置
    num_epochs = 150
    batch_size = 8
    learning_rate = 0.001
    patience = 30

    # 5-fold交叉验证
    kfold = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(graph_list), 1):
        print(f"\n--- Fold {fold}/5 ---")

        # 准备数据
        train_graphs = [graph_list[i] for i in train_idx]
        val_graphs = [graph_list[i] for i in val_idx]

        train_dataset = GraphDataset(train_graphs)
        val_dataset = GraphDataset(val_graphs)

        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                 shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size,
                               shuffle=False, collate_fn=collate_fn)

        # 初始化模型
        model = OptimizedGNN(**config).to(device)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0001)
        criterion = nn.MSELoss()

        # 训练
        best_val_rho = -1
        patience_counter = 0

        for epoch in range(num_epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_rho, _, _ = evaluate(model, val_loader, device)

            if val_rho > best_val_rho:
                best_val_rho = val_rho
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{num_epochs} - Loss: {train_loss:.4f}, Val Rho: {val_rho:.3f}, Best: {best_val_rho:.3f}")

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        fold_results.append(best_val_rho)
        print(f"Fold {fold} 最佳 Rho: {best_val_rho:.3f}")

    # 汇总结果
    mean_rho = np.mean(fold_results)
    std_rho = np.std(fold_results)

    print(f"\n{'='*60}")
    print(f"种子 {seed} 训练完成!")
    print(f"5-Fold 平均 Rho: {mean_rho:.3f} ± {std_rho:.3f}")
    print(f"各Fold结果: {[f'{r:.3f}' for r in fold_results]}")
    print(f"{'='*60}\n")

    # 保存结果
    results = {
        'seed': seed,
        'gpu': gpu,
        'mean_rho': float(mean_rho),
        'within_seed_std': float(std_rho),
        'fold_rhos': [float(r) for r in fold_results],
        'config': config
    }

    output_path = Path(output_dir) / f'seed_{seed}.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"结果已保存到: {output_path}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output_dir', type=str, required=True)

    args = parser.parse_args()

    train_single_seed(args.data_path, args.seed, args.gpu, args.output_dir)
