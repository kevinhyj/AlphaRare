"""
训练脚本: CHD binder + 5折交叉验证

配置: Boltz2 single only (384D)

修改: 保存训练集上表现最好的模型（而非验证集）

命令行参数:
    --seed: 随机种子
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
    """训练单个fold - 基于验证集最佳模型中训练集最好的"""

    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 准备数据
    train_data = [graph_data_list[i] for i in train_indices]
    val_data = [graph_data_list[i] for i in val_indices]

    train_dataset = GraphDataset(train_data)
    val_dataset = GraphDataset(val_data)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # 创建模型
    model = OptimizedGNN(
        num_esm2_layers=1,
        esm2_dim=node_dim,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.3,
        use_scalar_mix=False
    ).to(device)

    # 优化器和损失
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
    criterion = nn.MSELoss()

    # 训练循环
    # 策略: 保存验证集上表现最好的模型中，训练集表现最好的
    best_val_rho = -np.inf  # 验证集最佳
    best_train_rho_at_best_val = -np.inf  # 在最佳验证集表现时的训练集rho
    best_epoch = 0
    patience = 50
    no_improve = 0

    log_file.write(f"\n{'='*80}\n")
    log_file.write(f"Fold {fold_idx}\n")
    log_file.write(f"{'='*80}\n")
    log_file.write(f"Train: {len(train_indices)} samples, Val: {len(val_indices)} samples\n")
    log_file.write(f"保存策略: 验证集最佳模型中，训练集表现最好的\n\n")

    for epoch in range(200):
        train_loss, train_rho = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_rho, val_preds, val_targets = validate(model, val_loader, criterion, device)

        # 验证集表现更好的情况
        if val_rho > best_val_rho:
            best_val_rho = val_rho
            best_train_rho_at_best_val = train_rho  # 记录此时的训练集rho
            best_epoch = epoch
            no_improve = 0

            # 保存模型
            model_path = output_dir / f'fold{fold_idx}_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_rho': train_rho,
                'val_rho': val_rho,
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, model_path)

        # 验证集表现相同，但训练集表现更好
        elif val_rho == best_val_rho and train_rho > best_train_rho_at_best_val:
            best_train_rho_at_best_val = train_rho
            best_epoch = epoch

            # 重新保存模型
            model_path = output_dir / f'fold{fold_idx}_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_rho': train_rho,
                'val_rho': val_rho,
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, model_path)

        else:
            no_improve += 1

        # 每10个epoch记录一次
        if (epoch + 1) % 10 == 0:
            log_file.write(f"Epoch {epoch+1:3d}: Train Loss={train_loss:.4f}, Rho={train_rho:.4f} | "
                          f"Val Loss={val_loss:.4f}, Rho={val_rho:.4f} | BestVal={best_val_rho:.4f}@{best_epoch+1}(Train@Best={best_train_rho_at_best_val:.4f})\n")
            log_file.flush()

        # Early stopping
        if no_improve >= patience:
            log_file.write(f"\nEarly stopping at epoch {epoch+1}\n")
            break

    log_file.write(f"\nBest Val Rho: {best_val_rho:.4f} at epoch {best_epoch+1}\n")
    log_file.write(f"Train Rho at Best Val: {best_train_rho_at_best_val:.4f}\n")

    return best_val_rho, best_train_rho_at_best_val


def main():
    parser = argparse.ArgumentParser(description='Train CHD binder GNN (Save Best Train)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--gpu', type=int, default=0, help='GPU编号')

    args = parser.parse_args()

    node_dim = 384

    print("="*80)
    print(f"CHD Binder 训练配置 (基于训练集保存)")
    print("="*80)
    print(f"节点特征: Boltz2 single ({node_dim}D)")
    print(f"边特征: Boltz2 pair (128D)")
    print(f"随机种子: {args.seed}")
    print(f"GPU: {args.gpu}")
    print(f"保存策略: 训练集上表现最好的模型")
    print("="*80)

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}')
    print(f"\n使用设备: {device} - {torch.cuda.get_device_name(args.gpu)}")

    # 加载数据
    data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/data/chd_boltz2_single_topk8.pkl')
    print(f"\n加载数据: {data_file}")

    with open(data_file, 'rb') as f:
        graph_data_list = pickle.load(f)

    print(f"样本数量: {len(graph_data_list)}")

    # 输出目录
    output_dir = Path(f'/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/results/chd_boltz2_single_seed{args.seed}')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n输出目录: {output_dir}")

    # 日志文件
    log_file = open(output_dir / 'training.log', 'w')
    log_file.write(f"训练开始: {datetime.now()}\n")
    log_file.write(f"节点维度: {node_dim}\n")
    log_file.write(f"随机种子: {args.seed}\n")
    log_file.write(f"GPU: {args.gpu}\n")
    log_file.write(f"保存策略: 验证集最佳模型中，训练集表现最好的\n")

    # 5折交叉验证
    kfold = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_results = []

    print("\n开始5折交叉验证...")
    print("="*80)

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(graph_data_list), 1):
        print(f"\n训练 Fold {fold_idx}/5...")

        best_val_rho, best_train_at_best_val = train_single_fold(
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
            'best_val_rho': best_val_rho,
            'best_train_at_best_val': best_train_at_best_val,
            'n_train': len(train_idx),
            'n_val': len(val_idx)
        })

        print(f"✓ Fold {fold_idx}: Best Val Rho = {best_val_rho:.4f}, Train@BestVal = {best_train_at_best_val:.4f}")

    # 汇总结果
    print("\n" + "="*80)
    print("5折交叉验证结果")
    print("="*80)

    df_results = pd.DataFrame(fold_results)
    print(df_results.to_string(index=False))

    mean_val_rho = df_results['best_val_rho'].mean()
    mean_train_at_best_val = df_results['best_train_at_best_val'].mean()

    print(f"\n平均 Best Val Rho: {mean_val_rho:.4f}")
    print(f"平均 Train@BestVal: {mean_train_at_best_val:.4f}")
    print("="*80)

    # 保存汇总结果
    log_file.write("\n" + "="*80 + "\n")
    log_file.write("5折交叉验证结果\n")
    log_file.write("="*80 + "\n")
    log_file.write(df_results.to_string(index=False) + "\n")
    log_file.write(f"\n平均 Best Val Rho: {mean_val_rho:.4f}\n")
    log_file.write(f"平均 Train@BestVal: {mean_train_at_best_val:.4f}\n")
    log_file.write(f"训练结束: {datetime.now()}\n")
    log_file.close()

    # 保存结果CSV
    results_csv = output_dir / 'fold_results.csv'
    df_results.to_csv(results_csv, index=False)
    print(f"\n✓ 结果保存到: {results_csv}")

    print("\n训练完成!")


if __name__ == "__main__":
    main()
