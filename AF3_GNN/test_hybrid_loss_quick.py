"""
快速测试混合损失函数 - 训练1个fold验证效果
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from optimized_gnn_models import OptimizedGNN
from ranking_losses import HybridLoss


class GraphDataset(Dataset):
    def __init__(self, graph_data_list):
        self.graphs = graph_data_list

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        return {
            'node_features': torch.FloatTensor(graph['node_features']),
            'edge_index': torch.LongTensor(graph['edge_index']),
            'edge_features': torch.FloatTensor(graph['edge_features']),
            'label': torch.FloatTensor([graph['label']]),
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


def quick_test(loss_type='hybrid'):
    """快速测试不同损失函数的效果"""
    
    print("="*80)
    print(f"快速测试: {loss_type.upper()} Loss")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}\n")

    # 加载数据
    data_file = Path('data/single_layer_topk8_graph.pkl')
    with open(data_file, 'rb') as f:
        all_data = pickle.load(f)
    
    # 80-20划分
    train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=42)
    
    train_dataset = GraphDataset(train_data)
    val_dataset = GraphDataset(val_data)
    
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
    
    # 选择损失函数
    if loss_type == 'mse':
        criterion = nn.MSELoss()
        use_hybrid = False
    elif loss_type == 'hybrid':
        criterion = HybridLoss(mse_weight=0.3, ranking_weight=0.7, margin=0.5, diff_threshold=0.5)
        use_hybrid = True
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    print(f"训练样本: {len(train_data)}, 验证样本: {len(val_data)}")
    print(f"损失函数: {loss_type.upper()}\n")

    # 训练50个epoch快速测试
    for epoch in range(50):
        model.train()
        for batch in train_loader:
            node_features = batch['node_features'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_features = batch['edge_features'].to(device)
            labels = batch['labels'].to(device)
            num_edges = batch['num_edges'].to(device)

            optimizer.zero_grad()
            predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
            
            if use_hybrid:
                loss, _, _ = criterion(predictions, labels)
            else:
                loss = criterion(predictions, labels)
                
            loss.backward()
            optimizer.step()

        # 评估
        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            val_preds = []
            val_labels = []
            
            with torch.no_grad():
                for batch in val_loader:
                    node_features = batch['node_features'].to(device)
                    edge_index = batch['edge_index'].to(device)
                    edge_features = batch['edge_features'].to(device)
                    num_edges = batch['num_edges'].to(device)
                    labels = batch['labels']

                    predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
                    val_preds.extend(predictions.cpu().numpy())
                    val_labels.extend(labels.numpy())
            
            val_preds = np.array(val_preds)
            val_labels = np.array(val_labels)
            
            rho, _ = spearmanr(val_preds, val_labels)
            pred_range = val_preds.max() - val_preds.min()
            
            print(f"Epoch {epoch+1:3d}: Val Rho={rho:.4f}, "
                  f"预测范围=[{val_preds.min():.3f}, {val_preds.max():.3f}] "
                  f"(跨度={pred_range:.3f})")

    print("\n" + "="*80)
    print("测试完成!")
    print("="*80)
    return rho, pred_range


if __name__ == "__main__":
    print("\n" + "="*80)
    print("对比测试: MSE Loss vs Hybrid Loss")
    print("="*80)
    print()
    
    # 测试MSE
    print("\n【1/2】测试原始MSE Loss...")
    mse_rho, mse_range = quick_test('mse')
    
    print("\n\n")
    
    # 测试Hybrid
    print("\n【2/2】测试混合损失 Hybrid Loss (MSE 30% + Ranking 70%)...")
    hybrid_rho, hybrid_range = quick_test('hybrid')
    
    # 对比总结
    print("\n\n" + "="*80)
    print("对比总结")
    print("="*80)
    print(f"\nMSE Loss:")
    print(f"  Spearman相关: {mse_rho:.4f}")
    print(f"  预测值范围: {mse_range:.4f}")
    
    print(f"\nHybrid Loss (MSE 30% + Ranking 70%):")
    print(f"  Spearman相关: {hybrid_rho:.4f}")
    print(f"  预测值范围: {hybrid_range:.4f}")
    
    print(f"\n改善:")
    print(f"  Spearman提升: {hybrid_rho - mse_rho:+.4f}")
    print(f"  范围扩大: {hybrid_range / mse_range:.2f}x")
    
    if hybrid_range > mse_range:
        print(f"\n✓ 混合损失成功扩大了预测值范围!")
    print("="*80)
