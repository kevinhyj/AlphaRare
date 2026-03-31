"""
分析训练过程中预测值的范围变化
在训练的不同阶段检查预测值分布
"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import torch
import pickle
from pathlib import Path
from optimized_gnn_models import OptimizedGNN
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold

class GraphDataset(Dataset):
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

def get_predictions(model, loader, device):
    """获取所有预测值和标签"""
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

    return np.array(all_predictions), np.array(all_labels)

def analyze_epoch(model, train_loader, val_loader, device, epoch):
    """分析某个epoch的预测值分布"""
    train_preds, train_labels = get_predictions(model, train_loader, device)
    val_preds, val_labels = get_predictions(model, val_loader, device)

    print(f"\nEpoch {epoch}:")
    print(f"  训练集:")
    print(f"    标签: [{train_labels.min():.3f}, {train_labels.max():.3f}], "
          f"均值={train_labels.mean():.3f}, std={train_labels.std():.3f}")
    print(f"    预测: [{train_preds.min():.3f}, {train_preds.max():.3f}], "
          f"均值={train_preds.mean():.3f}, std={train_preds.std():.3f}")
    print(f"    预测范围跨度: {train_preds.max() - train_preds.min():.4f}")

    print(f"  验证集:")
    print(f"    标签: [{val_labels.min():.3f}, {val_labels.max():.3f}], "
          f"均值={val_labels.mean():.3f}, std={val_labels.std():.3f}")
    print(f"    预测: [{val_preds.min():.3f}, {val_preds.max():.3f}], "
          f"均值={val_preds.mean():.3f}, std={val_preds.std():.3f}")
    print(f"    预测范围跨度: {val_preds.max() - val_preds.min():.4f}")

def train_one_epoch(model, loader, optimizer, criterion, device):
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

def main():
    print("="*70)
    print("分析训练过程中预测值范围的变化")
    print("="*70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}\n")

    # 加载数据
    data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl')
    with open(data_file, 'rb') as f:
        data = pickle.load(f)

    # 只分析Fold 2
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(data), 1):
        if fold_idx != 2:
            continue

        print(f"分析 Fold {fold_idx}")
        print(f"训练集: {len(train_idx)} 样本, 验证集: {len(val_idx)} 样本\n")

        # 准备数据
        train_graphs = [data[i] for i in train_idx]
        val_graphs = [data[i] for i in val_idx]

        train_dataset = GraphDataset(train_graphs)
        val_dataset = GraphDataset(val_graphs)

        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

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

        # 分析初始状态
        print("="*70)
        analyze_epoch(model, train_loader, val_loader, device, 0)

        # 训练并分析
        for epoch in range(1, 31):
            loss = train_one_epoch(model, train_loader, optimizer, criterion, device)

            if epoch in [1, 2, 3, 5, 10, 20, 30]:
                analyze_epoch(model, train_loader, val_loader, device, epoch)

        print("\n" + "="*70)
        print("分析完成!")

if __name__ == '__main__':
    main()
