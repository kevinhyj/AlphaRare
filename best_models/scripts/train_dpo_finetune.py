"""
DPO 微调训练脚本 (小样本优化版)

针对 36 个训练样本的特殊设计:
1. 动态列表采样 - 每个列表从训练集中随机采样
2. 小列表长度 (4-6) - 保证每个 epoch 有足够的更新
3. 3折交叉验证 - 每折更多训练样本
4. 基于 best_models 目录下的 MSE 模型进行微调

使用方法:
    # af3_single_only 模型 DPO 微调
    cd best_models && python scripts/train_dpo_finetune.py --model af3_single_only --seed 456 --gpu 0

    # 调整超参数
    cd best_models && python scripts/train_dpo_finetune.py --model af3_single_only --seed 456 --gpu 0 \
        --list_size 4 --lr 5e-5 --epochs 30

    # esm2_af3_combined 模型
    cd best_models && python scripts/train_dpo_finetune.py --model esm2_af3_combined --seed 42 --gpu 0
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
from scipy.stats import spearmanr, kendalltau
from datetime import datetime
import sys
import os
from pathlib import Path

# 添加模型目录到路径 (af3_single_only 模型目录)
BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / 'af3_single_only_with_receptor_seed456'
sys.path.insert(0, str(MODEL_DIR))

from optimized_gnn_models import OptimizedGNN
from dpo_loss import PlackettLuceLoss

# 输出路径
OUTPUT_DIR = BASE_DIR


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
            'activity': torch.FloatTensor([graph['activity']]),
            'name': graph.get('name', str(idx))
        }


def collate_fn(batch):
    """自定义collate函数,处理变长图 (用于 DPO 列表采样)"""
    if len(batch) == 1:
        item = batch[0]
        return {
            'node_features': item['node_features'].unsqueeze(0),
            'edge_index': item['edge_index'].unsqueeze(0),
            'edge_features': item['edge_features'].unsqueeze(0),
            'num_edges': item['num_edges'],
            'activity': item['activity'],
            'name': [item['name']]
        }

    # 可变长图处理: 不直接cat,而是分别存储
    node_features = [item['node_features'].unsqueeze(0) for item in batch]
    edge_index = [item['edge_index'].unsqueeze(0) for item in batch]
    edge_features = [item['edge_features'].unsqueeze(0) for item in batch]
    num_edges = [item['num_edges'] for item in batch]
    activity = torch.stack([item['activity'] for item in batch])
    names = [item['name'] for item in batch]

    # 计算每个图的起始索引 (用于区分不同图)
    node_counts = [feat.shape[1] for feat in node_features]  # (1, N, D)
    edge_counts = [idx.shape[2] for idx in edge_index]  # (1, 2, E)

    # 累计偏移量
    node_offsets = [0]
    edge_offsets = [0]
    for nc in node_counts[:-1]:
        node_offsets.append(node_offsets[-1] + nc)
    for ec in edge_counts[:-1]:
        edge_offsets.append(edge_offsets[-1] + ec)

    # 重新索引 edge_index
    new_edge_indices = []
    for idx, offset in zip(edge_index, edge_offsets):
        if idx.numel() > 0:
            new_idx = idx.clone()
            new_idx[0, 0, :] = idx[0, 0, :] + offset
            new_idx[0, 1, :] = idx[0, 1, :] + offset
            new_edge_indices.append(new_idx)

    return {
        'node_features': torch.cat(node_features, dim=1),  # (1, N_total, D)
        'edge_index': torch.cat(new_edge_indices, dim=2),  # (1, 2, E_total)
        'edge_features': torch.cat(edge_features, dim=1),  # (1, N_total, N_total, D)
        'num_edges': torch.cat(num_edges, dim=0),
        'activity': activity,
        'name': names,
        '_node_offsets': node_offsets,  # 保存偏移量供模型使用
        '_node_counts': node_counts
    }


class DynamicListSampler:
    """
    动态列表采样器 - 专为小样本设计

    核心思想：每次从训练集中随机采样 N 个样本组成一个列表
    这样可以用少量样本进行多轮训练
    """

    def __init__(self, dataset, list_size=4):
        self.dataset = dataset
        self.list_size = list_size

    def sample_list(self):
        """采样一个列表,返回样本索引"""
        indices = np.random.choice(len(self.dataset), self.list_size, replace=False)
        return indices

    def __iter__(self):
        """迭代生成多个列表"""
        while True:
            yield self.sample_list()


def train_epoch_dpo(model, sampler, sampler_iter, optimizer, criterion, device, lists_per_epoch=20):
    """DPO 训练一个 epoch"""
    model.train()
    total_loss = 0
    all_predictions = []
    all_targets = []

    dataset = sampler.dataset

    for _ in range(lists_per_epoch):
        # 采样一个列表
        indices = next(sampler_iter)

        # 分别处理每个样本,然后合并结果
        batch_preds = []
        batch_targets = []

        for idx in indices:
            sample = dataset[idx]

            # 准备单样本数据 (batch_size=1)
            node_features = sample['node_features'].unsqueeze(0).to(device)
            edge_index = sample['edge_index'].unsqueeze(0).to(device)
            edge_features = sample['edge_features'].unsqueeze(0).to(device)
            num_edges = sample['num_edges'].to(device)
            activity = sample['activity'].to(device)

            # 前向传播 (不在 no_grad 中，要计算梯度)
            output = model(node_features, edge_index, edge_features, num_edges)

            batch_preds.append(output)
            batch_targets.append(activity)

        # 合并成 batch
        batch_preds = torch.cat(batch_preds)  # (list_size, 1)
        batch_targets = torch.cat(batch_targets)  # (list_size, 1)

        optimizer.zero_grad()
        loss = criterion(batch_preds, batch_targets)
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        all_predictions.extend(batch_preds.detach().cpu().numpy())
        all_targets.extend(batch_targets.cpu().numpy())

    avg_loss = total_loss / lists_per_epoch
    predictions = np.array(all_predictions).flatten()
    targets = np.array(all_targets).flatten()
    rho, _ = spearmanr(predictions, targets)

    return avg_loss, rho


def validate_dpo(model, val_loader, criterion, device):
    """验证 DPO 模型"""
    model.eval()
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch in val_loader:
            node_features = batch['node_features'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_features = batch['edge_features'].to(device)
            num_edges = batch['num_edges'].to(device)
            activity = batch['activity'].to(device)

            output = model(node_features, edge_index, edge_features, num_edges)

            all_predictions.extend(output.cpu().numpy().flatten())
            all_targets.extend(activity.cpu().numpy().flatten())

    predictions = np.array(all_predictions).flatten()
    targets = np.array(all_targets).flatten()
    rho, _ = spearmanr(predictions, targets)
    tau, _ = kendalltau(predictions, targets)

    return rho, tau, predictions, targets


def train_single_fold(fold_idx, train_indices, val_indices, graph_data_list,
                      node_dim, device, args, output_dir, log_file):
    """训练单个 fold"""

    # 准备数据
    train_data = [graph_data_list[i] for i in train_indices]
    val_data = [graph_data_list[i] for i in val_indices]

    train_dataset = GraphDataset(train_data)
    val_dataset = GraphDataset(val_data)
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

    # 加载预训练权重 (从 best_models 目录)
    pretrained_path = Path(args.pretrained_dir) / f'fold{fold_idx}_best.pth'
    if pretrained_path.exists():
        print(f"  加载预训练权重: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print(f"  警告: 找不到预训练模型 {pretrained_path}")

    # [新增] 冻结投影层和GNN层，只训练MLP (36个样本只能训练最后几层)
    model.freeze_gnn()
    print(f"  已冻结投影层+GNN, 仅微调 MLP")

    # 统计可训练参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数: 总{total_params:,}, 可训练{trainable_params:,} ({100*trainable_params/total_params:.1f}%)")

    # 动态列表采样器
    sampler = DynamicListSampler(train_dataset, list_size=args.list_size)

    # 优化器和损失函数
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    criterion = PlackettLuceLoss(temperature=args.temp)

    # 训练循环
    best_val_rho = -np.inf
    best_epoch = 0
    patience = args.patience
    no_improve = 0

    log_file.write(f"\n{'='*60}\n")
    log_file.write(f"Fold {fold_idx}: Train {len(train_data)}, Val {len(val_data)}\n")
    log_file.write(f"{'='*60}\n")

    # 计算每个 epoch 需要的列表数
    lists_per_epoch = max(10, len(train_data) // args.list_size * 3)

    # 创建采样器迭代器
    sampler_iter = iter(sampler)

    for epoch in range(args.epochs):
        train_loss, train_rho = train_epoch_dpo(
            model, sampler, sampler_iter, optimizer, criterion, device, lists_per_epoch
        )
        val_rho, val_tau, _, _ = validate_dpo(model, val_loader, criterion, device)

        # 日志
        if (epoch + 1) % 5 == 0:
            log_msg = f"Epoch {epoch+1:3d}: Train Loss={train_loss:.4f}, Rho={train_rho:.4f} | Val Rho={val_rho:.4f}, Tau={val_tau:.4f}"
            print(f"  {log_msg}")
            log_file.write(log_msg + "\n")
            log_file.flush()

        # 保存最佳模型
        if val_rho > best_val_rho:
            best_val_rho = val_rho
            best_epoch = epoch
            no_improve = 0

            model_path = output_dir / f'fold{fold_idx}_dpo_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_rho': val_rho,
                'config': {
                    'list_size': args.list_size,
                    'lr': args.lr,
                    'temp': args.temp
                }
            }, model_path)
        else:
            no_improve += 1

        # Early stopping
        if no_improve >= patience:
            log_file.write(f"Early stopping at epoch {epoch+1}\n")
            break

    log_file.write(f"Best Val Rho: {best_val_rho:.4f} at epoch {best_epoch+1}\n")
    print(f"  Best Val Rho: {best_val_rho:.4f}")

    return best_val_rho


def main():
    parser = argparse.ArgumentParser(description='DPO Finetuning for Small Data')

    # 基础参数
    parser.add_argument('--model', type=str, required=True,
                       choices=['af3_single_only', 'esm2_af3_combined'],
                       help='模型变体')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU编号')

    # DPO 超参数
    parser.add_argument('--list_size', type=int, default=4,
                       help='列表长度 (小样本建议 4-6)')
    parser.add_argument('--lr', type=float, default=5e-5,
                       help='学习率')
    parser.add_argument('--temp', type=float, default=0.1,
                       help='温度系数')
    parser.add_argument('--epochs', type=int, default=30,
                       help='训练轮数')
    parser.add_argument('--patience', type=int, default=15,
                       help='早停耐心值')

    args = parser.parse_args()

    # 模型配置映射
    model_configs = {
        'af3_single_only': {
            'node_dim': 384,
            'pretrained_dir': BASE_DIR / 'af3_single_only_with_receptor_seed456',
            'data_file': BASE_DIR / 'af3_single_only_with_receptor_seed456' / 'with_receptor_af3_single_only_topk8.pkl',
            'desc': 'AF3 single only (384D)'
        },
        'esm2_af3_combined': {
            'node_dim': 1664,
            'pretrained_dir': BASE_DIR / 'esm2_af3_combined_with_receptor_seed42',
            'data_file': BASE_DIR / 'esm2_af3_combined_with_receptor_seed42' / 'with_receptor_esm2_af3_combined_topk8.pkl',
            'desc': 'ESM2 + AF3 combined (1664D)'
        }
    }

    config = model_configs[args.model]
    node_dim = config['node_dim']
    args.pretrained_dir = config['pretrained_dir']

    print("="*70)
    print("DPO 微调训练 (小样本优化版)")
    print("="*70)
    print(f"模型: {args.model} ({config['desc']})")
    print(f"节点维度: {node_dim}")
    print(f"随机种子: {args.seed}")
    print(f"GPU: {args.gpu}")
    print(f"列表长度: {args.list_size}")
    print(f"学习率: {args.lr}")
    print(f"温度: {args.temp}")
    print("="*70)

    # 设备
    device = torch.device(f'cuda:{args.gpu}')
    print(f"\n使用设备: {device}")

    # 加载数据
    data_file = Path(config['data_file'])
    print(f"加载数据: {data_file}")

    with open(data_file, 'rb') as f:
        graph_data_list = pickle.load(f)

    print(f"样本数量: {len(graph_data_list)}")
    activities = [d['activity'] for d in graph_data_list]
    print(f"活性值范围: {min(activities):.2f} - {max(activities):.2f}")

    # 输出目录 (在 best_models 下)
    dpo_output_dir = OUTPUT_DIR / f'dpo_{args.model}_seed{args.seed}'
    dpo_output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n输出目录: {dpo_output_dir}")

    # 日志
    log_file = open(dpo_output_dir / 'dpo_training.log', 'w')
    log_file.write(f"DPO 微调训练开始: {datetime.now()}\n")
    log_file.write(f"模型: {args.model}\n")
    log_file.write(f"节点维度: {node_dim}\n")
    log_file.write(f"列表长度: {args.list_size}\n")
    log_file.write(f"学习率: {args.lr}\n")
    log_file.write(f"温度: {args.temp}\n")
    log_file.write(f"预训练模型: {config['pretrained_dir']}\n")

    # 3折交叉验证 (小样本用3折)
    kfold = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_results = []

    print("\n开始5折交叉验证...")
    print("-"*70)

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(graph_data_list), 1):
        print(f"\n训练 Fold {fold_idx}/5...")

        val_rho = train_single_fold(
            fold_idx=fold_idx,
            train_indices=train_idx,
            val_indices=val_idx,
            graph_data_list=graph_data_list,
            node_dim=node_dim,
            device=device,
            args=args,
            output_dir=dpo_output_dir,
            log_file=log_file
        )

        fold_results.append({
            'fold': fold_idx,
            'val_rho': val_rho,
            'n_train': len(train_idx),
            'n_val': len(val_idx)
        })

        print(f"  Fold {fold_idx} 完成: Val Rho = {val_rho:.4f}")

    # 汇总
    print("\n" + "="*70)
    print("3折交叉验证结果")
    print("="*70)

    df_results = pd.DataFrame(fold_results)
    print(df_results.to_string(index=False))

    mean_rho = df_results['val_rho'].mean()
    std_rho = df_results['val_rho'].std()

    print(f"\n平均 Spearman: {mean_rho:.4f} ± {std_rho:.4f}")
    print("="*70)

    # 保存结果
    log_file.write("\n" + "="*70 + "\n")
    log_file.write("3折交叉验证结果\n")
    log_file.write("="*70 + "\n")
    log_file.write(df_results.to_string(index=False) + "\n")
    log_file.write(f"\n平均 Spearman: {mean_rho:.4f} ± {std_rho:.4f}\n")
    log_file.write(f"训练结束: {datetime.now()}\n")
    log_file.close()

    # 保存 CSV
    df_results.to_csv(dpo_output_dir / 'fold_results.csv', index=False)
    print(f"\n结果保存到: {dpo_output_dir}")

    # 汇总信息
    summary = {
        'model': args.model,
        'node_dim': node_dim,
        'seed': args.seed,
        'list_size': args.list_size,
        'lr': args.lr,
        'temp': args.temp,
        'mean_val_rho': mean_rho,
        'std_val_rho': std_rho,
        'fold_results': fold_results,
        'pretrained_dir': config['pretrained_dir']
    }

    with open(dpo_output_dir / 'summary.pkl', 'wb') as f:
        pickle.dump(summary, f)

    print("\n训练完成!")


if __name__ == "__main__":
    main()
