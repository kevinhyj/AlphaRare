"""
+NTD_FL预测：8种子串行训练（避免多进程问题）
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
import sys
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

def train_one_seed(seed, gpu_id, all_data, mse_weight, ranking_weight, diff_threshold, margin):
    """训练单个种子"""
    
    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    
    device = torch.device(f'cuda:{gpu_id}')
    
    print(f"\n{'='*80}")
    print(f"Seed {seed} 开始训练 (GPU {gpu_id})")
    print(f"{'='*80}")
    sys.stdout.flush()
    
    # 输出目录
    output_dir = Path(f'results/ntdfl_seed{seed}_hybrid_mse85rank15_topk8')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 5-Fold交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_spearman = []
    fold_ranges = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(all_data), 1):
        print(f"\n[Seed {seed}] Fold {fold_idx}/5")
        sys.stdout.flush()
        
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
            mse_weight=mse_weight,
            ranking_weight=ranking_weight,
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
            for batch in train_loader:
                node_features = batch['node_features'].to(device)
                edge_index = batch['edge_index'].to(device)
                edge_features = batch['edge_features'].to(device)
                labels = batch['labels'].to(device)
                num_edges = batch['num_edges'].to(device)
                
                optimizer.zero_grad()
                predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
                loss, _, _ = criterion(predictions, labels)
                loss.backward()
                optimizer.step()
            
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
            
            if epoch % 10 == 0:
                print(f"  Epoch {epoch:3d}: Rho={rho:.4f}")
                sys.stdout.flush()
            
            # 早停
            if rho > best_val_rho:
                best_val_rho = rho
                patience_counter = 0
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'val_rho': best_val_rho,
                    'epoch': epoch
                }, output_dir / f'fold{fold_idx}_best.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break
        
        pred_range = val_preds.max() - val_preds.min()
        fold_spearman.append(best_val_rho)
        fold_ranges.append(pred_range)
        
        print(f"  Fold {fold_idx} 完成: Rho={best_val_rho:.4f}, Range={pred_range:.1f}")
        sys.stdout.flush()
    
    mean_rho = np.mean(fold_spearman)
    std_rho = np.std(fold_spearman)
    mean_range = np.mean(fold_ranges)
    
    print(f"\n[Seed {seed}] 完成: Rho={mean_rho:.4f}±{std_rho:.4f}, Range={mean_range:.1f}")
    sys.stdout.flush()
    
    # 保存总结
    summary = {
        'seed': seed,
        'fold_spearman': fold_spearman,
        'mean_spearman': mean_rho,
        'std_spearman': std_rho,
        'mean_range': mean_range
    }
    
    with open(output_dir / 'training_summary.pkl', 'wb') as f:
        pickle.dump(summary, f)
    
    return summary

def main():
    print("="*80)
    print("+NTD_FL预测：8种子串行训练")
    print("="*80)
    sys.stdout.flush()
    
    # 加载数据
    data_file = Path('data/single_layer_topk8_ntdfl_graph.pkl')
    with open(data_file, 'rb') as f:
        all_data = pickle.load(f)
    
    labels = [item['label'] for item in all_data]
    print(f"样本数: {len(all_data)}")
    print(f"+NTD_FL范围: [{min(labels):.0f}, {max(labels):.0f}]")
    print(f"混合损失: MSE 0.85 + Ranking 0.15")
    print(f"diff_threshold=3000, margin=1000")
    print("="*80)
    sys.stdout.flush()
    
    # 8个种子，3个GPU轮流使用
    seeds = [42, 123, 456, 789, 2023, 2024, 2025, 3407]
    gpus = [0, 1, 2]
    
    all_results = []
    
    for i, seed in enumerate(seeds):
        gpu_id = gpus[i % len(gpus)]
        result = train_one_seed(
            seed=seed,
            gpu_id=gpu_id,
            all_data=all_data,
            mse_weight=0.85,
            ranking_weight=0.15,
            diff_threshold=3000.0,
            margin=1000.0
        )
        all_results.append(result)
    
    # 总结
    print("\n" + "="*80)
    print("8种子训练完成")
    print("="*80)
    
    mean_rhos = [r['mean_spearman'] for r in all_results]
    
    for r in all_results:
        print(f"Seed {r['seed']:4d}: Rho={r['mean_spearman']:.4f}±{r['std_spearman']:.4f}, Range={r['mean_range']:.1f}")
    
    print("-"*80)
    print(f"平均:      Rho={np.mean(mean_rhos):.4f}±{np.std(mean_rhos):.4f}")
    print(f"最佳种子: {all_results[np.argmax(mean_rhos)]['seed']} (Rho={max(mean_rhos):.4f})")
    print("="*80)
    
    # 保存总结
    overall_summary = {
        'seeds': seeds,
        'individual_results': all_results,
        'mean_across_seeds': np.mean(mean_rhos),
        'std_across_seeds': np.std(mean_rhos)
    }
    
    with open('results/ntdfl_8seeds_summary.pkl', 'wb') as f:
        pickle.dump(overall_summary, f)
    
    print("总结已保存: results/ntdfl_8seeds_summary.pkl")

if __name__ == "__main__":
    main()
