"""
训练脚本: 混合边特征 (monomer + with_receptor pair) + 5折交叉验证

边特征: monomer pair (128D) + with_receptor pair (128D) = 256D
支持节点特征:
- af3_single_only: 384D
- esm2_af3_combined: 1664D

命令行参数:
    --variant: 节点特征变体 (af3_single_only | esm2_af3_combined)
    --seed: 随机种子 (42, 123, 456)
    --gpu: GPU编号
"""

import argparse
import numpy as np
import pandas as pd
import pickle
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
from datetime import datetime
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

from optimized_gnn_models import OptimizedGNN


class GraphDataset(Dataset):
    """图数据集"""

    def __init__(self, graph_data_list):
        self.data = graph_data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        graph = self.data[idx]
        return {
            'node_features': torch.FloatTensor(graph['node_features']),
            'edge_index': torch.LongTensor(graph['edge_index']),
            'edge_features': torch.FloatTensor(graph['edge_features']),
            'num_edges': torch.LongTensor([graph['num_edges']]),
            'activity': torch.FloatTensor([graph['activity']])
        }


def collate_fn(batch):
    """自定义collate函数,处理变长图"""
    node_features = [item['node_features'].unsqueeze(0) for item in batch]
    edge_index = [item['edge_index'].unsqueeze(0) for item in batch]
    edge_features = [item['edge_features'].unsqueeze(0) for item in batch]
    num_edges = [item['num_edges'] for item in batch]
    activity = torch.stack([item['activity'] for item in batch])

    if len(batch) == 1:
        return {
            'node_features': node_features[0],
            'edge_index': edge_index[0],
            'edge_features': edge_features[0],
            'num_edges': num_edges[0],
            'activity': activity
        }
    else:
        return {
            'node_features': torch.cat(node_features, dim=0),
            'edge_index': torch.cat(edge_index, dim=0),
            'edge_features': torch.cat(edge_features, dim=0),
            'num_edges': torch.cat(num_edges, dim=0),
            'activity': activity
        }


def train_epoch(model, loader, optimizer, criterion, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    predictions = []
    targets = []

    for batch in loader:
        node_features = batch['node_features'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_features = batch['edge_features'].to(device)
        num_edges = batch['num_edges'].to(device)
        activity = batch['activity'].to(device)

        optimizer.zero_grad()
        output = model(node_features, edge_index, edge_features, num_edges)
        loss = criterion(output, activity)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predictions.extend(output.detach().cpu().numpy())
        targets.extend(activity.detach().cpu().numpy())

    avg_loss = total_loss / len(loader)
    predictions = np.array(predictions).flatten()
    targets = np.array(targets).flatten()
    rho, _ = spearmanr(predictions, targets)

    return avg_loss, rho


def validate(model, loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            node_features = batch['node_features'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_features = batch['edge_features'].to(device)
            num_edges = batch['num_edges'].to(device)
            activity = batch['activity'].to(device)

            output = model(node_features, edge_index, edge_features, num_edges)
            loss = criterion(output, activity)

            total_loss += loss.item()
            predictions.extend(output.cpu().numpy())
            targets.extend(activity.cpu().numpy())

    avg_loss = total_loss / len(loader)
    predictions = np.array(predictions).flatten()
    targets = np.array(targets).flatten()
    rho, _ = spearmanr(predictions, targets)

    return avg_loss, rho, predictions, targets


def train_single_fold(fold_idx, train_indices, val_indices, graph_data_list,
                      node_dim, device, seed, output_dir, log_file):
    """训练单个fold"""

    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 准备数据
    train_data = [graph_data_list[i] for i in train_indices]
    val_data = [graph_data_list[i] for i in val_indices]

    train_dataset = GraphDataset(train_data)
    val_dataset = GraphDataset(val_data)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # 创建模型 - 注意edge_dim=256 (混合边特征)
    model = OptimizedGNN(
        num_esm2_layers=1,
        esm2_dim=node_dim,
        edge_dim=256,  # 256D混合边特征
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.3,
        use_scalar_mix=False
    ).to(device)

    # 优化器和损失
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    criterion = nn.MSELoss()

    # 训练循环
    best_val_rho = -np.inf
    best_epoch = 0
    patience = 50
    no_improve = 0

    log_file.write(f"\n{'='*80}\n")
    log_file.write(f"Fold {fold_idx}\n")
    log_file.write(f"{'='*80}\n")
    log_file.write(f"Train: {len(train_indices)} samples, Val: {len(val_indices)} samples\n\n")

    for epoch in range(200):
        train_loss, train_rho = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_rho, val_preds, val_targets = validate(model, val_loader, criterion, device)

        # 保存最佳模型
        if val_rho > best_val_rho:
            best_val_rho = val_rho
            best_epoch = epoch
            no_improve = 0

            # 保存模型
            model_path = output_dir / f'fold{fold_idx}_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_rho': val_rho,
                'val_loss': val_loss,
            }, model_path)

        else:
            no_improve += 1

        # 每10个epoch记录一次
        if (epoch + 1) % 10 == 0:
            log_file.write(f"Epoch {epoch+1:3d}: Train Loss={train_loss:.4f}, Rho={train_rho:.4f} | "
                          f"Val Loss={val_loss:.4f}, Rho={val_rho:.4f} | Best={best_val_rho:.4f}@{best_epoch+1}\n")
            log_file.flush()

        # Early stopping
        if no_improve >= patience:
            log_file.write(f"\nEarly stopping at epoch {epoch+1}\n")
            break

    log_file.write(f"\nBest Val Rho: {best_val_rho:.4f} at epoch {best_epoch+1}\n")

    return best_val_rho


def main():
    parser = argparse.ArgumentParser(description='Train hybrid pair GNN')
    parser.add_argument('--variant', type=str, required=True,
                       choices=['af3_single_only', 'esm2_af3_combined'],
                       help='节点特征变体')
    parser.add_argument('--seed', type=int, required=True,
                       help='随机种子')
    parser.add_argument('--gpu', type=int, required=True,
                       help='GPU编号')

    args = parser.parse_args()

    # 配置
    variant_configs = {
        'af3_single_only': {'node_dim': 384, 'desc': 'AF3 single + hybrid pair'},
        'esm2_af3_combined': {'node_dim': 1664, 'desc': 'ESM2 + AF3 + hybrid pair'}
    }

    config = variant_configs[args.variant]
    node_dim = config['node_dim']

    print("="*80)
    print(f"训练配置 (混合边特征)")
    print("="*80)
    print(f"变体: {args.variant} ({config['desc']})")
    print(f"节点维度: {node_dim}")
    print(f"边维度: 256 (monomer 128 + with_receptor 128)")
    print(f"随机种子: {args.seed}")
    print(f"GPU: {args.gpu}")
    print("="*80)

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}')
    print(f"\n使用设备: {device} - {torch.cuda.get_device_name(args.gpu)}")

    # 加载数据
    data_file = Path(f'data/hybrid_pair_{args.variant}_topk8.pkl')
    print(f"\n加载数据: {data_file}")

    with open(data_file, 'rb') as f:
        graph_data_list = pickle.load(f)

    print(f"样本数量: {len(graph_data_list)}")

    # 输出目录
    output_dir = Path(f'results/hybrid_pair_{args.variant}_seed{args.seed}')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n输出目录: {output_dir}")

    # 日志文件
    log_file = open(output_dir / 'training.log', 'w')
    log_file.write(f"训练开始: {datetime.now()}\n")
    log_file.write(f"变体: {args.variant}\n")
    log_file.write(f"节点维度: {node_dim}\n")
    log_file.write(f"边维度: 256 (hybrid)\n")
    log_file.write(f"随机种子: {args.seed}\n")
    log_file.write(f"GPU: {args.gpu}\n")

    # 5折交叉验证
    kfold = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_results = []

    print("\n开始5折交叉验证...")
    print("="*80)

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(graph_data_list), 1):
        print(f"\n训练 Fold {fold_idx}/5...")

        val_rho = train_single_fold(
            fold_idx=fold_idx,
            train_indices=train_idx,
            val_indices=val_idx,
            graph_data_list=graph_data_list,
            node_dim=node_dim,
            device=device,
            seed=args.seed,
            output_dir=output_dir,
            log_file=log_file
        )

        fold_results.append({
            'fold': fold_idx,
            'val_rho': val_rho,
            'n_train': len(train_idx),
            'n_val': len(val_idx)
        })

        print(f"✓ Fold {fold_idx} 完成: Val Rho = {val_rho:.4f}")

    # 汇总结果
    print("\n" + "="*80)
    print("5折交叉验证结果")
    print("="*80)

    df_results = pd.DataFrame(fold_results)
    print(df_results.to_string(index=False))

    mean_rho = df_results['val_rho'].mean()
    std_rho = df_results['val_rho'].std()

    print(f"\n平均 Spearman: {mean_rho:.4f} ± {std_rho:.4f}")
    print("="*80)

    # 保存汇总结果
    log_file.write("\n" + "="*80 + "\n")
    log_file.write("5折交叉验证结果\n")
    log_file.write("="*80 + "\n")
    log_file.write(df_results.to_string(index=False) + "\n")
    log_file.write(f"\n平均 Spearman: {mean_rho:.4f} ± {std_rho:.4f}\n")
    log_file.write(f"训练结束: {datetime.now()}\n")
    log_file.close()

    # 保存结果CSV
    results_csv = output_dir / 'fold_results.csv'
    df_results.to_csv(results_csv, index=False)
    print(f"\n✓ 结果保存到: {results_csv}")

    # 保存汇总信息
    summary = {
        'variant': args.variant,
        'node_dim': node_dim,
        'edge_dim': 256,
        'seed': args.seed,
        'mean_val_rho': mean_rho,
        'std_val_rho': std_rho,
        'fold_results': fold_results
    }

    summary_file = output_dir / 'summary.pkl'
    with open(summary_file, 'wb') as f:
        pickle.dump(summary, f)

    print(f"✓ 汇总保存到: {summary_file}")
    print("\n训练完成!")


if __name__ == "__main__":
    main()
