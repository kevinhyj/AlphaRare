"""
调试:检查模型加载后是否状态正确
"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import torch
import pickle
from pathlib import Path
from optimized_gnn_models import OptimizedGNN
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from torch.utils.data import Dataset, DataLoader

# 复制训练代码中的Dataset和collate_fn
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

def evaluate(model, loader, device):
    """与训练代码完全相同的评估函数"""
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

def main():
    print("="*70)
    print("调试: 使用训练代码相同的评估流程测试Fold 2")
    print("="*70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}\n")

    # 加载数据
    data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl')
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    print(f"数据集大小: {len(data)}\n")

    # KFold分割
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(data), 1):
        if fold_idx != 2:  # 只测试Fold 2
            continue

        print(f"测试 Fold {fold_idx}")
        print(f"  训练集: {len(train_idx)} 样本")
        print(f"  验证集: {len(val_idx)} 样本\n")

        # 准备数据（与训练代码完全相同）
        val_graphs = [data[i] for i in val_idx]
        val_dataset = GraphDataset(val_graphs)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

        # 加载模型
        model_path = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/seed42_single_layer_topk8/fold2_best.pth')

        model = OptimizedGNN(
            num_esm2_layers=1,
            esm2_dim=1280,
            edge_dim=128,
            hidden_dim=256,
            num_gnn_layers=2,
            dropout=0.3,
            use_scalar_mix=False
        )

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint)
        model = model.to(device)

        # 评估（与训练代码完全相同的流程）
        val_rho, val_preds, val_labels = evaluate(model, val_loader, device)

        print(f"使用DataLoader评估:")
        print(f"  Val Rho: {val_rho:.4f}")
        print(f"  预测值范围: [{min(val_preds):.4f}, {max(val_preds):.4f}]")
        print(f"  真实值范围: [{min(val_labels):.4f}, {max(val_labels):.4f}]")
        print(f"  训练时记录的 Best Val Rho: 0.9286")
        print(f"  JSON预期: 0.6070")
        print()

        # 打印详细的预测值
        print("详细预测:")
        for i, (pred, true) in enumerate(zip(val_preds, val_labels)):
            print(f"  样本{i+1}: 真实={true:.4f}, 预测={pred:.4f}")

if __name__ == '__main__':
    main()
