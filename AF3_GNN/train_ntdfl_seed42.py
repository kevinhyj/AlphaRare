"""
+NTD_FL预测：Seed 42训练
使用最佳模型配置：单层ESM2 + AF3 pair + Top8 + 注意力池化 + 混合损失
"""

import numpy as np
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

# GraphDataset和collate_fn定义
class GraphDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'node_features': torch.FloatTensor(item['node_features']),
            'edge_index': torch.LongTensor(item['edge_index']),
            'edge_features': torch.FloatTensor(item['edge_features']),
            'label': torch.FloatTensor([item['label']]),
            'num_edges': item['num_edges']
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

def main():
    print("="*80)
    print("+NTD_FL预测：Seed 42训练")
    print("最佳模型配置: 单层ESM2 + AF3 pair + Top8 + 注意力池化 + 混合损失")
    print("="*80)

    # 设置随机种子
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)

    device = torch.device('cuda:0')

    # 加载数据
    data_file = Path('data/single_layer_topk8_ntdfl_graph.pkl')
    with open(data_file, 'rb') as f:
        all_data = pickle.load(f)

    labels = [item['label'] for item in all_data]
    label_range = max(labels) - min(labels)

    print(f"\n数据统计:")
    print(f"  样本数: {len(all_data)}")
    print(f"  +NTD_FL范围: [{min(labels):.0f}, {max(labels):.0f}]")
    print(f"  数据范围: {label_range:.0f}")
    print(f"  均值: {np.mean(labels):.0f}")
    print(f"  标准差: {np.std(labels):.0f}")

    # 混合损失参数（根据+NTD_FL的数据范围调整）
    diff_threshold = label_range * 0.30  # 30%的数据范围: ~5900
    margin = label_range * 0.05  # 5%的数据范围: ~1000

    print(f"\n混合损失配置:")
    print(f"  MSE权重: 0.85")
    print(f"  Ranking权重: 0.15")
    print(f"  diff_threshold: {diff_threshold:.0f} (30% of range)")
    print(f"  margin: {margin:.0f} (5% of range)")
    print("="*80)

    # 输出目录
    output_dir = Path(f'results/ntdfl_seed{seed}_hybrid_mse85rank15_topk8')
    output_dir.mkdir(parents=True, exist_ok=True)

    # 5-Fold交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_spearman = []
    fold_ranges = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(all_data), 1):
        print(f"\n{'='*80}")
        print(f"Fold {fold_idx}/5")
        print("="*80)

        train_data = [all_data[i] for i in train_idx]
        val_data = [all_data[i] for i in val_idx]

        train_dataset = GraphDataset(train_data)
        val_dataset = GraphDataset(val_data)

        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

        # 模型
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
        criterion = HybridLoss(
            mse_weight=0.85,
            ranking_weight=0.15,
            margin=margin,
            diff_threshold=diff_threshold,
            use_listwise=False
        )

        best_val_rho = -1
        patience_counter = 0
        patience = 30

        for epoch in range(150):
            # 训练
            model.train()
            train_losses = []
            for batch in train_loader:
                node_features = batch['node_features'].to(device)
                edge_index = batch['edge_index'].to(device)
                edge_features = batch['edge_features'].to(device)
                labels = batch['labels'].to(device)
                num_edges = batch['num_edges'].to(device)

                optimizer.zero_grad()
                predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
                loss, mse_val, ranking_val = criterion(predictions, labels)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            # 验证
            model.eval()
            val_preds = []
            val_targets = []

            with torch.no_grad():
                for batch in val_loader:
                    node_features = batch['node_features'].to(device)
                    edge_index = batch['edge_index'].to(device)
                    edge_features = batch['edge_features'].to(device)
                    labels = batch['labels']
                    num_edges = batch['num_edges'].to(device)

                    predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
                    val_preds.extend(predictions.cpu().numpy())
                    val_targets.extend(labels.numpy())

            val_preds = np.array(val_preds)
            val_targets = np.array(val_targets)

            rho, _ = spearmanr(val_preds, val_targets)
            pred_range = val_preds.max() - val_preds.min()

            if epoch % 10 == 0:
                avg_train_loss = np.mean(train_losses)
                print(f"Epoch {epoch:3d}: Loss={avg_train_loss:.4f}, Rho={rho:.4f}, Range={pred_range:.1f}")

            # 早停
            if rho > best_val_rho:
                best_val_rho = rho
                patience_counter = 0
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'val_rho': best_val_rho,
                    'pred_range': pred_range,
                    'epoch': epoch
                }, output_dir / f'fold{fold_idx}_best.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"早停于 Epoch {epoch}")
                    break

        # 加载最佳模型并获取最终预测范围
        checkpoint = torch.load(output_dir / f'fold{fold_idx}_best.pth')
        best_pred_range = checkpoint['pred_range']

        fold_spearman.append(best_val_rho)
        fold_ranges.append(best_pred_range)

        print(f"\nFold {fold_idx} 完成:")
        print(f"  最佳 Rho: {best_val_rho:.4f}")
        print(f"  预测范围: {best_pred_range:.1f}")

    mean_rho = np.mean(fold_spearman)
    std_rho = np.std(fold_spearman)
    mean_range = np.mean(fold_ranges)
    std_range = np.std(fold_ranges)

    print(f"\n{'='*80}")
    print("训练完成 - 最终结果")
    print("="*80)
    print(f"各Fold Spearman: {[f'{x:.4f}' for x in fold_spearman]}")
    print(f"各Fold 预测范围: {[f'{x:.1f}' for x in fold_ranges]}")
    print()
    print(f"平均 Spearman: {mean_rho:.4f} ± {std_rho:.4f}")
    print(f"平均预测范围: {mean_range:.1f} ± {std_range:.1f}")
    print(f"真实范围: {label_range:.1f}")
    print(f"范围恢复率: {mean_range/label_range*100:.1f}%")
    print("="*80)

    # 保存总结
    summary = {
        'seed': seed,
        'fold_spearman': fold_spearman,
        'mean_spearman': mean_rho,
        'std_spearman': std_rho,
        'fold_ranges': fold_ranges,
        'mean_range': mean_range,
        'std_range': std_range,
        'true_range': label_range,
        'mse_weight': 0.85,
        'ranking_weight': 0.15,
        'margin': margin,
        'diff_threshold': diff_threshold
    }

    with open(output_dir / 'training_summary.pkl', 'wb') as f:
        pickle.dump(summary, f)

    print(f"\n模型已保存到: {output_dir}/")
    print(f"总结已保存到: {output_dir}/training_summary.pkl")

if __name__ == "__main__":
    main()
