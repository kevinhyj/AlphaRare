"""
用种子42训练单层ESM2 + Top-K=8模型，并保存每个fold的最佳模型
用于模型集成预测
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
        predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
        loss = criterion(predictions, labels)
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
            num_edges = batch['num_edges'].to(device)
            labels = batch['labels']

            predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    rho, _ = spearmanr(all_predictions, all_labels)
    return rho, all_predictions, all_labels


def train_fold(train_data, val_data, fold_idx, device, output_dir):
    """训练单个fold"""
    print(f"\n{'='*70}")
    print(f"Fold {fold_idx}")
    print(f"{'='*70}")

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
    criterion = nn.MSELoss()

    best_val_rho = -1
    patience_counter = 0
    patience = 30

    for epoch in range(150):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        train_rho, _, _ = evaluate(model, train_loader, device)
        val_rho, _, _ = evaluate(model, val_loader, device)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}: Loss={train_loss:.4f}, "
                  f"Train Rho={train_rho:.4f}, Val Rho={val_rho:.4f}")

        # 保存最佳模型
        if val_rho > best_val_rho:
            best_val_rho = val_rho
            patience_counter = 0
            model_path = output_dir / f'fold{fold_idx}_best.pth'
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    print(f"\nBest Val Rho: {best_val_rho:.4f}")

    return best_val_rho


def main():
    print("="*70)
    print("用种子42训练单层ESM2 + Top-K=8模型")
    print("保存每个fold的最佳模型用于集成预测")
    print("="*70)

    # 设置随机种子
    random_seed = 42
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

    # 设备
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"\n使用设备: {device}")
    print(f"随机种子: {random_seed}")

    # 加载数据
    data_path = Path('data/single_layer_topk8_graph.pkl')
    print(f"\n加载数据: {data_path}")

    with open(data_path, 'rb') as f:
        graph_data_list = pickle.load(f)

    print(f"数据量: {len(graph_data_list)}")

    # 创建输出目录
    output_dir = Path('results/seed42_single_layer_topk8')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {output_dir}")

    # 5-fold交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=random_seed)
    fold_rhos = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(graph_data_list), 1):
        train_data = [graph_data_list[i] for i in train_idx]
        val_data = [graph_data_list[i] for i in val_idx]

        val_rho = train_fold(train_data, val_data, fold_idx, device, output_dir)
        fold_rhos.append(val_rho)

    # 总结
    print("\n" + "="*70)
    print("训练完成!")
    print("="*70)
    print(f"\n各fold验证集Rho:")
    for i, rho in enumerate(fold_rhos, 1):
        print(f"  Fold {i}: {rho:.4f}")

    print(f"\n平均: {np.mean(fold_rhos):.4f} ± {np.std(fold_rhos):.4f}")
    print(f"\n模型已保存至: {output_dir}")
    print(f"  - fold1_best.pth")
    print(f"  - fold2_best.pth")
    print(f"  - fold3_best.pth")
    print(f"  - fold4_best.pth")
    print(f"  - fold5_best.pth")


if __name__ == '__main__':
    main()
