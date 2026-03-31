"""
+NTD_FL预测 - 8种子并行训练
使用混合损失（MSE 0.85 + Ranking 0.15）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import EdgeConv, global_mean_pool
import numpy as np
import pickle
import random
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
import os
from datetime import datetime
import multiprocessing as mp

# ======================== 模型定义 ========================
class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x, batch):
        attn_weights = torch.softmax(self.attention(x), dim=0)
        weighted = x * attn_weights

        batch_size = batch.max().item() + 1
        out = torch.zeros(batch_size, x.size(1), device=x.device)

        for i in range(batch_size):
            mask = (batch == i)
            out[i] = weighted[mask].sum(dim=0)

        return out

class OptimizedGNN(nn.Module):
    def __init__(self, node_dim=1280, edge_dim=128, hidden_dim=256, dropout=0.3):
        super(OptimizedGNN, self).__init__()

        self.conv1 = EdgeConv(
            nn.Sequential(
                nn.Linear(2 * node_dim + edge_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ),
            aggr='mean'
        )

        self.conv2 = EdgeConv(
            nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ),
            aggr='mean'
        )

        self.attention_pool = AttentionPooling(hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        edge_attr_expanded = edge_attr[data.edge_index[0]]
        x_expanded = torch.cat([x[edge_index[0]], x[edge_index[1]], edge_attr_expanded], dim=1)
        x = self.conv1(x_expanded, edge_index)

        edge_attr_expanded = edge_attr[data.edge_index[0]]
        x_expanded = torch.cat([x[edge_index[0]], x[edge_index[1]], edge_attr_expanded], dim=1)
        x = self.conv2(x_expanded, edge_index)

        x = self.attention_pool(x, batch)
        x = self.mlp(x)

        return x.squeeze()

# ======================== 混合损失函数 ========================
class HybridLoss(nn.Module):
    def __init__(self, mse_weight=0.85, ranking_weight=0.15, margin=1000.0, diff_threshold=2950.0):
        super(HybridLoss, self).__init__()
        self.mse_weight = mse_weight
        self.ranking_weight = ranking_weight
        self.margin = margin
        self.diff_threshold = diff_threshold

    def forward(self, predictions, targets):
        # MSE损失
        mse_loss = F.mse_loss(predictions, targets)

        # Ranking损失
        ranking_loss = 0.0
        n = len(targets)
        pair_count = 0

        for i in range(n):
            for j in range(i + 1, n):
                diff = targets[i] - targets[j]
                if abs(diff) >= self.diff_threshold:
                    if diff > 0:
                        ranking_loss += F.relu(self.margin - (predictions[i] - predictions[j]))
                    else:
                        ranking_loss += F.relu(self.margin - (predictions[j] - predictions[i]))
                    pair_count += 1

        if pair_count > 0:
            ranking_loss = ranking_loss / pair_count

        total_loss = self.mse_weight * mse_loss + self.ranking_weight * ranking_loss

        return total_loss, mse_loss, ranking_loss

# ======================== 数据加载 ========================
def load_data(data_path):
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    return data

def create_pyg_data(sample):
    x = torch.FloatTensor(sample['node_features'])
    edge_index = torch.LongTensor(sample['edge_index'])
    edge_attr = torch.FloatTensor(sample['edge_features'])
    y = torch.FloatTensor([sample['label']])

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

# ======================== 训练函数 ========================
def train_single_seed(args):
    seed, gpu_id = args

    # 设置设备
    device = torch.device(f'cuda:{gpu_id}')

    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # 加载数据
    data_path = '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/multilayer_topk8_ntdfl_graph.pkl'
    raw_data = load_data(data_path)

    # 创建输出目录
    result_dir = f'/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/ntdfl_seed{seed}_hybrid_mse85rank15'
    os.makedirs(result_dir, exist_ok=True)

    # 日志文件
    log_file = os.path.join(result_dir, 'training.log')

    def log_print(msg):
        print(f"[Seed {seed}] {msg}")
        with open(log_file, 'a') as f:
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {msg}\n")

    log_print(f"开始训练 - GPU {gpu_id}")
    log_print(f"数据: {len(raw_data)}个样本")
    log_print(f"混合损失: MSE 0.85 + Ranking 0.15")
    log_print(f"参数: margin=1000, diff_threshold=2950")

    # 5-fold交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(raw_data), 1):
        log_print(f"\n{'='*60}")
        log_print(f"Fold {fold}/5")
        log_print(f"{'='*60}")

        # 准备数据
        train_data = [create_pyg_data(raw_data[i]) for i in train_idx]
        val_data = [create_pyg_data(raw_data[i]) for i in val_idx]

        train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=8, shuffle=False)

        # 初始化模型
        model = OptimizedGNN(node_dim=1280, edge_dim=128, hidden_dim=256, dropout=0.3).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        criterion = HybridLoss(mse_weight=0.85, ranking_weight=0.15, margin=1000.0, diff_threshold=2950.0)

        # 训练
        best_rho = -1
        best_epoch = 0
        patience = 30
        no_improve = 0

        for epoch in range(1, 151):
            # 训练阶段
            model.train()
            train_loss = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch)
                loss, mse_l, rank_l = criterion(out, batch.y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            # 验证阶段
            model.eval()
            val_preds = []
            val_targets = []

            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    out = model(batch)
                    val_preds.extend(out.cpu().numpy())
                    val_targets.extend(batch.y.cpu().numpy())

            val_preds = np.array(val_preds)
            val_targets = np.array(val_targets)

            rho, _ = spearmanr(val_preds, val_targets)

            if epoch % 10 == 0:
                log_print(f"Epoch {epoch:3d} | Train Loss: {train_loss/len(train_loader):.4f} | Val Rho: {rho:.4f}")

            # 早停
            if rho > best_rho:
                best_rho = rho
                best_epoch = epoch
                no_improve = 0
                # 保存最佳模型
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'val_rho': best_rho,
                    'epoch': best_epoch,
                    'loss_config': {
                        'mse_weight': 0.85,
                        'ranking_weight': 0.15,
                        'margin': 1000.0,
                        'diff_threshold': 2950.0
                    }
                }, os.path.join(result_dir, f'fold{fold}_best.pth'))
            else:
                no_improve += 1
                if no_improve >= patience:
                    log_print(f"早停于 epoch {epoch}")
                    break

        log_print(f"Fold {fold} 最佳: Rho={best_rho:.4f} (Epoch {best_epoch})")
        fold_results.append(best_rho)

    # 计算平均性能
    mean_rho = np.mean(fold_results)
    std_rho = np.std(fold_results)

    log_print(f"\n{'='*60}")
    log_print(f"Seed {seed} 最终结果")
    log_print(f"{'='*60}")
    log_print(f"各fold Spearman: {fold_results}")
    log_print(f"平均 Spearman: {mean_rho:.4f} ± {std_rho:.4f}")

    # 保存结果
    result = {
        'seed': seed,
        'fold_spearman': fold_results,
        'mean_spearman': mean_rho,
        'std_spearman': std_rho,
        'loss_config': {
            'mse_weight': 0.85,
            'ranking_weight': 0.15,
            'margin': 1000.0,
            'diff_threshold': 2950.0
        }
    }

    with open(os.path.join(result_dir, 'training_summary.pkl'), 'wb') as f:
        pickle.dump(result, f)

    return result

# ======================== 主函数 ========================
def main():
    # 8个种子
    seeds = [42, 123, 456, 789, 2023, 2024, 2025, 3407]

    # 3个GPU循环使用
    gpus = [0, 1, 2]

    # 创建任务列表：(seed, gpu_id)
    tasks = [(seed, gpus[i % len(gpus)]) for i, seed in enumerate(seeds)]

    print("=" * 80)
    print("+NTD_FL预测 - 8种子并行训练")
    print("=" * 80)
    print(f"种子: {seeds}")
    print(f"GPU分配: {tasks}")
    print(f"混合损失: MSE 0.85 + Ranking 0.15")
    print(f"参数: margin=1000, diff_threshold=2950")
    print("=" * 80)

    # 并行训练
    with mp.Pool(processes=len(gpus)) as pool:
        results = pool.map(train_single_seed, tasks)

    # 汇总结果
    print("\n" + "=" * 80)
    print("8种子训练完成 - 结果汇总")
    print("=" * 80)

    all_mean_rhos = [r['mean_spearman'] for r in results]

    for r in results:
        print(f"Seed {r['seed']:4d}: Mean Rho = {r['mean_spearman']:.4f} ± {r['std_spearman']:.4f}")

    print("-" * 80)
    print(f"8种子平均: {np.mean(all_mean_rhos):.4f} ± {np.std(all_mean_rhos):.4f}")
    print(f"最佳种子: {results[np.argmax(all_mean_rhos)]['seed']} (Rho={max(all_mean_rhos):.4f})")
    print(f"最差种子: {results[np.argmin(all_mean_rhos)]['seed']} (Rho={min(all_mean_rhos):.4f})")
    print("=" * 80)

    # 保存汇总结果
    summary = {
        'seeds': seeds,
        'results': results,
        'mean_across_seeds': np.mean(all_mean_rhos),
        'std_across_seeds': np.std(all_mean_rhos),
        'best_seed': results[np.argmax(all_mean_rhos)]['seed'],
        'best_performance': max(all_mean_rhos)
    }

    with open('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/ntdfl_8seeds_summary.pkl', 'wb') as f:
        pickle.dump(summary, f)

    print(f"\n汇总结果已保存到: results/ntdfl_8seeds_summary.pkl")

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
