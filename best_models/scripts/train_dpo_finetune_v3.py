"""
DPO 微调训练脚本 v3 (全参微调 + 差异化学习率)

核心改进：
1. 全参微调 (Full Fine-tuning) - 解冻所有参数
2. 差异化学习率 (Differential Learning Rates)
   - GNN层: lr=1e-6 (极小，保护预训练特征)
   - MLP/Attention层: lr=1e-4 (较大，快速学习新规则)
3. 强正则化 (dropout=0.5)
4. 更多训练轮次

使用方法:
    cd best_models && python scripts/train_dpo_finetune_v3.py --model af3_single_only --seed 456 --gpu 0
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

# 基础目录
BASE_DIR = Path(__file__).parent.parent


def get_model_dir(model_type, seed):
    """根据模型类型和seed获取模型目录"""
    if model_type == 'af3_single_only':
        return BASE_DIR / f'af3_single_only_with_receptor_seed{seed}'
    elif model_type == 'esm2_af3_combined':
        return BASE_DIR / f'esm2_af3_combined_with_receptor_seed{seed}'
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# 延迟导入
OptimizedGNN = None
PlackettLuceLoss = None


def setup_imports(model_dir):
    """设置导入路径"""
    global OptimizedGNN, PlackettLuceLoss
    sys.path.insert(0, str(model_dir))
    sys.path.insert(0, str(BASE_DIR / 'scripts'))

    from optimized_gnn_models import OptimizedGNN as _OptimizedGNN
    from dpo_loss import PlackettLuceLoss as _PlackettLuceLoss

    OptimizedGNN = _OptimizedGNN
    PlackettLuceLoss = _PlackettLuceLoss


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
    """自定义collate函数,处理变长图"""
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

    node_features = [item['node_features'].unsqueeze(0) for item in batch]
    edge_index = [item['edge_index'].unsqueeze(0) for item in batch]
    edge_features = [item['edge_features'].unsqueeze(0) for item in batch]
    num_edges = [item['num_edges'] for item in batch]
    activity = torch.stack([item['activity'] for item in batch])
    names = [item['name'] for item in batch]

    node_counts = [feat.shape[1] for feat in node_features]
    edge_counts = [idx.shape[2] for idx in edge_index]

    node_offsets = [0]
    edge_offsets = [0]
    for nc in node_counts[:-1]:
        node_offsets.append(node_offsets[-1] + nc)
    for ec in edge_counts[:-1]:
        edge_offsets.append(edge_offsets[-1] + ec)

    new_edge_indices = []
    for idx, offset in zip(edge_index, edge_offsets):
        if idx.numel() > 0:
            new_idx = idx.clone()
            new_idx[0, 0, :] = idx[0, 0, :] + offset
            new_idx[0, 1, :] = idx[0, 1, :] + offset
            new_edge_indices.append(new_idx)

    return {
        'node_features': torch.cat(node_features, dim=1),
        'edge_index': torch.cat(new_edge_indices, dim=2),
        'edge_features': torch.cat(edge_features, dim=1),
        'num_edges': torch.cat(num_edges, dim=0),
        'activity': activity,
        'name': names,
        '_node_offsets': node_offsets,
        '_node_counts': node_counts
    }


class DynamicListSampler:
    """动态列表采样器"""

    def __init__(self, dataset, list_size=4):
        self.dataset = dataset
        self.list_size = list_size

    def sample_list(self):
        indices = np.random.choice(len(self.dataset), self.list_size, replace=False)
        return indices

    def __iter__(self):
        while True:
            yield self.sample_list()


def reset_mlp_head(model):
    """重置MLP预测头的所有参数"""
    print("  重置 MLP 预测头和注意力池化层参数...")

    for layer in model.mlp:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    for layer in model.pool_attn:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    print("  MLP 头参数已重置")


def train_epoch_dpo(model, sampler, sampler_iter, optimizer, criterion, device, lists_per_epoch=20):
    """DPO 训练一个 epoch"""
    model.train()
    total_loss = 0
    all_predictions = []
    all_targets = []

    dataset = sampler.dataset

    for _ in range(lists_per_epoch):
        indices = next(sampler_iter)
        batch_preds = []
        batch_targets = []

        for idx in indices:
            sample = dataset[idx]
            node_features = sample['node_features'].unsqueeze(0).to(device)
            edge_index = sample['edge_index'].unsqueeze(0).to(device)
            edge_features = sample['edge_features'].unsqueeze(0).to(device)
            num_edges = sample['num_edges'].to(device)
            activity = sample['activity'].to(device)

            output = model(node_features, edge_index, edge_features, num_edges)
            batch_preds.append(output)
            batch_targets.append(activity)

        batch_preds = torch.cat(batch_preds)
        batch_targets = torch.cat(batch_targets)

        optimizer.zero_grad()
        loss = criterion(batch_preds, batch_targets)
        loss.backward()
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
    """训练单个 fold (全参微调 + 差异化学习率)"""

    train_data = [graph_data_list[i] for i in train_indices]
    val_data = [graph_data_list[i] for i in val_indices]

    train_dataset = GraphDataset(train_data)
    val_dataset = GraphDataset(val_data)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # 使用强dropout (0.5) 防止过拟合
    model = OptimizedGNN(
        num_esm2_layers=1,
        esm2_dim=node_dim,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.5,  # 强正则化
        use_scalar_mix=False
    ).to(device)

    pretrained_path = Path(args.pretrained_dir) / f'fold{fold_idx}_best.pth'
    if pretrained_path.exists():
        print(f"  加载预训练权重: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print(f"  警告: 找不到预训练模型 {pretrained_path}")

    # =======================================================
    # 全参微调 + 差异化学习率
    # =======================================================
    # 解冻所有参数
    for param in model.parameters():
        param.requires_grad = True

    print(f"  >>> [全参微调] 开启差异化学习率模式")

    # 分离GNN参数和Head参数
    gnn_params = []
    head_params = []

    for name, param in model.named_parameters():
        if 'mlp' in name or 'pool_attn' in name:
            head_params.append(param)
        else:
            gnn_params.append(param)

    # 差异化学习率配置
    gnn_lr = 1e-6   # GNN层：极小学习率，保护预训练特征
    head_lr = args.lr  # Head层：大学习率

    optimizer = torch.optim.AdamW([
        {'params': gnn_params, 'lr': gnn_lr, 'weight_decay': 1e-2},
        {'params': head_params, 'lr': head_lr, 'weight_decay': 1e-2}
    ])

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数: 总{total_params:,}, GNN lr={gnn_lr}, Head lr={head_lr}")

    # 重置MLP头参数
    if args.reset_mlp:
        reset_mlp_head(model)

    criterion = PlackettLuceLoss(temperature=args.temp)

    best_val_rho = -np.inf
    best_epoch = 0
    patience = args.patience
    no_improve = 0

    log_file.write(f"\n{'='*60}\n")
    log_file.write(f"Fold {fold_idx}: Train {len(train_data)}, Val {len(val_data)}\n")
    log_file.write(f"全参微调: GNN lr={gnn_lr}, Head lr={head_lr}, dropout=0.5\n")
    log_file.write(f"{'='*60}\n")

    lists_per_epoch = max(10, len(train_data) // args.list_size * 3)
    sampler = DynamicListSampler(train_dataset, list_size=args.list_size)
    sampler_iter = iter(sampler)

    for epoch in range(args.epochs):
        train_loss, train_rho = train_epoch_dpo(
            model, sampler, sampler_iter, optimizer, criterion, device, lists_per_epoch
        )
        val_rho, val_tau, _, _ = validate_dpo(model, val_loader, criterion, device)

        if (epoch + 1) % 5 == 0:
            log_msg = f"Epoch {epoch+1:3d}: Train Loss={train_loss:.4f}, Rho={train_rho:.4f} | Val Rho={val_rho:.4f}, Tau={val_tau:.4f}"
            print(f"  {log_msg}")
            log_file.write(log_msg + "\n")
            log_file.flush()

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
                    'temp': args.temp,
                    'gnn_lr': gnn_lr,
                    'head_lr': head_lr,
                    'dropout': 0.5
                }
            }, model_path)
        else:
            no_improve += 1

        if no_improve >= patience:
            log_file.write(f"Early stopping at epoch {epoch+1}\n")
            break

    log_file.write(f"Best Val Rho: {best_val_rho:.4f} at epoch {best_epoch+1}\n")
    print(f"  Best Val Rho: {best_val_rho:.4f}")

    return best_val_rho


def main():
    parser = argparse.ArgumentParser(description='DPO Finetuning v3 (Full Fine-tuning)')

    parser.add_argument('--model', type=str, required=True,
                       choices=['af3_single_only', 'esm2_af3_combined'],
                       help='模型变体')
    parser.add_argument('--seed', type=int, required=True,
                       help='随机种子 (用于选择预训练模型)')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU编号')

    parser.add_argument('--list_size', type=int, default=4,
                       help='列表长度')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Head层学习率 (GNN层固定为1e-6)')
    parser.add_argument('--temp', type=float, default=0.1,
                       help='温度系数')
    parser.add_argument('--epochs', type=int, default=200,
                       help='训练轮数 (需要更多轮次因为GNN学习率很小)')
    parser.add_argument('--patience', type=int, default=40,
                       help='早停耐心值')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='验证批次大小')
    parser.add_argument('--reset_mlp', action='store_true', default=True,
                       help='是否重置MLP头参数')

    args = parser.parse_args()

    # 获取模型目录
    model_dir = get_model_dir(args.model, args.seed)
    if not model_dir.exists():
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")

    # 设置导入路径
    setup_imports(model_dir)

    # 模型配置
    if args.model == 'af3_single_only':
        node_dim = 384
        data_file = model_dir / 'with_receptor_af3_single_only_topk8.pkl'
    else:
        node_dim = 1664
        data_file = model_dir / 'with_receptor_esm2_af3_combined_topk8.pkl'

    args.pretrained_dir = model_dir

    print("="*70)
    print("DPO 微调训练 v3 (全参微调 + 差异化学习率)")
    print("="*70)
    print(f"模型: {args.model}")
    print(f"节点维度: {node_dim}")
    print(f"随机种子: {args.seed}")
    print(f"预训练模型: {model_dir}")
    print(f"GPU: {args.gpu}")
    print(f"列表长度: {args.list_size}")
    print(f"Head学习率: {args.lr}")
    print(f"GNN学习率: 1e-6 (固定)")
    print(f"Dropout: 0.5")
    print(f"训练轮数: {args.epochs}")
    print(f"早停patience: {args.patience}")
    print("="*70)

    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device(f'cuda:{args.gpu}')
    print(f"\n使用设备: {device}")

    print(f"加载数据: {data_file}")
    with open(data_file, 'rb') as f:
        graph_data_list = pickle.load(f)

    print(f"样本数量: {len(graph_data_list)}")
    activities = [d['activity'] for d in graph_data_list]
    print(f"活性值范围: {min(activities):.2f} - {max(activities):.2f}")

    # 输出目录
    dpo_output_dir = BASE_DIR / f'dpo_{args.model}_seed{args.seed}_v3'
    dpo_output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n输出目录: {dpo_output_dir}")

    log_file = open(dpo_output_dir / 'dpo_training.log', 'w')
    log_file.write(f"DPO v3 全参微调训练开始: {datetime.now()}\n")
    log_file.write(f"模型: {args.model}\n")
    log_file.write(f"节点维度: {node_dim}\n")
    log_file.write(f"随机种子: {args.seed}\n")
    log_file.write(f"列表长度: {args.list_size}\n")
    log_file.write(f"Head学习率: {args.lr}\n")
    log_file.write(f"GNN学习率: 1e-6\n")
    log_file.write(f"Dropout: 0.5\n")
    log_file.write(f"重置MLP: {args.reset_mlp}\n")
    log_file.write(f"预训练模型: {model_dir}\n")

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

    print("\n" + "="*70)
    print("5折交叉验证结果")
    print("="*70)

    df_results = pd.DataFrame(fold_results)
    print(df_results.to_string(index=False))

    mean_rho = df_results['val_rho'].mean()
    std_rho = df_results['val_rho'].std()

    print(f"\n平均 Spearman: {mean_rho:.4f} ± {std_rho:.4f}")
    print("="*70)

    log_file.write("\n" + "="*70 + "\n")
    log_file.write("5折交叉验证结果\n")
    log_file.write("="*70 + "\n")
    log_file.write(df_results.to_string(index=False) + "\n")
    log_file.write(f"\n平均 Spearman: {mean_rho:.4f} ± {std_rho:.4f}\n")
    log_file.write(f"训练结束: {datetime.now()}\n")
    log_file.close()

    df_results.to_csv(dpo_output_dir / 'fold_results.csv', index=False)
    print(f"\n结果保存到: {dpo_output_dir}")

    summary = {
        'model': args.model,
        'version': 'v3',
        'node_dim': node_dim,
        'seed': args.seed,
        'list_size': args.list_size,
        'lr': args.lr,
        'gnn_lr': 1e-6,
        'temp': args.temp,
        'dropout': 0.5,
        'reset_mlp': args.reset_mlp,
        'mean_val_rho': mean_rho,
        'std_val_rho': std_rho,
        'fold_results': fold_results,
        'pretrained_dir': str(model_dir)
    }

    with open(dpo_output_dir / 'summary.pkl', 'wb') as f:
        pickle.dump(summary, f)

    print("\n训练完成!")


if __name__ == "__main__":
    main()
