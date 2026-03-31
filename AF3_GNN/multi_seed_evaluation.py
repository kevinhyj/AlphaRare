"""
多随机种子评测脚本

对最佳模型配置使用多个随机种子进行评测，验证结果稳定性

作者：Claude Code
日期：2025-11-11
"""

import numpy as np
import pandas as pd
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
from pathlib import Path
import json
from tqdm import tqdm
import warnings
import argparse
warnings.filterwarnings('ignore')

from optimized_gnn_models import OptimizedGNN


class GraphDataset(Dataset):
    """图数据集"""
    def __init__(self, graph_data_list):
        self.graphs = graph_data_list

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]

        node_features = torch.FloatTensor(graph['node_features'])
        label = torch.FloatTensor([graph['label']])

        # 处理边数据
        if graph['edge_index'] is not None:
            # 稀疏图
            edge_index = torch.LongTensor(graph['edge_index'])
            edge_features = torch.FloatTensor(graph['edge_features'])
        else:
            # 完整图
            seq_len = graph['seq_len']
            edge_feat_full = graph['edge_features']  # (seq_len, seq_len, 128)

            # 创建完整边索引
            src = np.repeat(np.arange(seq_len), seq_len)
            tgt = np.tile(np.arange(seq_len), seq_len)
            edge_index = torch.LongTensor(np.stack([src, tgt]))

            # 展平边特征
            edge_features = torch.FloatTensor(edge_feat_full.reshape(-1, 128))

        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'edge_features': edge_features,
            'label': label,
            'name': graph['name']
        }


def collate_fn(batch):
    """批处理函数 - 支持变长序列padding"""
    # 找到batch中最大的序列长度和边数
    max_seq_len = max(item['node_features'].shape[0] for item in batch)
    max_num_edges = max(item['edge_index'].shape[1] for item in batch)

    batch_size = len(batch)
    node_dim = batch[0]['node_features'].shape[-1]
    edge_dim = batch[0]['edge_features'].shape[-1]

    # 初始化padded张量
    if len(batch[0]['node_features'].shape) == 3:
        num_layers = batch[0]['node_features'].shape[1]
        padded_nodes = torch.zeros(batch_size, max_seq_len, num_layers, node_dim)
    else:
        padded_nodes = torch.zeros(batch_size, max_seq_len, node_dim)

    padded_edge_index = torch.zeros(batch_size, 2, max_num_edges, dtype=torch.long)
    padded_edge_features = torch.zeros(batch_size, max_num_edges, edge_dim)
    seq_lengths = []
    num_edges_list = []

    # 填充每个样本
    for i, item in enumerate(batch):
        seq_len = item['node_features'].shape[0]
        num_edges = item['edge_index'].shape[1]

        seq_lengths.append(seq_len)
        num_edges_list.append(num_edges)

        # Padding node features
        if len(item['node_features'].shape) == 3:
            padded_nodes[i, :seq_len, :, :] = item['node_features']
        else:
            padded_nodes[i, :seq_len, :] = item['node_features']

        # Padding edge data
        padded_edge_index[i, :, :num_edges] = item['edge_index']
        padded_edge_features[i, :num_edges, :] = item['edge_features']

    return {
        'node_features': padded_nodes,
        'edge_index': padded_edge_index,
        'edge_features': padded_edge_features,
        'seq_lengths': torch.LongTensor(seq_lengths),
        'num_edges': torch.LongTensor(num_edges_list),
        'labels': torch.cat([item['label'] for item in batch]),
        'names': [item['name'] for item in batch]
    }


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0

    for batch in dataloader:
        node_features = batch['node_features'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_features = batch['edge_features'].to(device)
        num_edges = batch['num_edges'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """评估模型"""
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            node_features = batch['node_features'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_features = batch['edge_features'].to(device)
            num_edges = batch['num_edges'].to(device)
            labels = batch['labels']

            predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 计算Spearman相关系数
    rho, _ = spearmanr(all_predictions, all_labels)

    return rho, all_predictions, all_labels


def train_single_seed(
    data_path,
    random_seed,
    use_scalar_mix=False,
    num_esm2_layers=8,
    hidden_dim=256,
    num_gnn_layers=2,
    dropout=0.3,
    batch_size=8,
    num_epochs=150,
    lr=0.001,
    patience=30,
    device='cuda'
):
    """
    使用单个随机种子训练模型（5-fold CV）

    Returns:
        mean_rho, std_rho, fold_rhos
    """
    # 设置随机种子
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)

    # 加载数据
    with open(data_path, 'rb') as f:
        graph_data_list = pickle.load(f)

    # 检查数据格式
    is_multilayer = (len(graph_data_list[0]['node_features'].shape) == 3)

    # 5折交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=random_seed)
    fold_rhos = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(graph_data_list), 1):
        # 准备数据
        train_graphs = [graph_data_list[i] for i in train_idx]
        val_graphs = [graph_data_list[i] for i in val_idx]

        train_dataset = GraphDataset(train_graphs)
        val_dataset = GraphDataset(val_graphs)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        # 创建模型
        model = OptimizedGNN(
            num_esm2_layers=num_esm2_layers if is_multilayer else 1,
            esm2_dim=1280,
            edge_dim=128,
            hidden_dim=hidden_dim,
            num_gnn_layers=num_gnn_layers,
            dropout=dropout,
            use_scalar_mix=use_scalar_mix and is_multilayer
        ).to(device)

        # 优化器和损失函数
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        criterion = nn.MSELoss()

        # 训练循环
        best_val_rho = -np.inf
        patience_counter = 0

        for epoch in range(num_epochs):
            # 训练
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

            # 验证
            val_rho, _, _ = evaluate(model, val_loader, device)

            # 早停检查
            if val_rho > best_val_rho:
                best_val_rho = val_rho
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        fold_rhos.append(best_val_rho)

    mean_rho = np.mean(fold_rhos)
    std_rho = np.std(fold_rhos)

    return mean_rho, std_rho, fold_rhos


def multi_seed_evaluation(
    data_path,
    seeds,
    use_scalar_mix=False,
    output_path=None,
    **kwargs
):
    """
    多随机种子评测

    Args:
        data_path: 数据路径
        seeds: 随机种子列表
        use_scalar_mix: 是否使用Scalar Mix
        output_path: 结果保存路径
        **kwargs: 其他训练参数

    Returns:
        results_dict: 完整结果字典
    """
    print(f"\n{'='*80}")
    print(f"多随机种子评测")
    print(f"{'='*80}")
    print(f"数据: {Path(data_path).name}")
    print(f"种子数: {len(seeds)}")
    print(f"随机种子: {seeds}")
    print(f"Scalar Mix: {use_scalar_mix}")
    print(f"{'='*80}\n")

    all_seed_results = []

    for seed in tqdm(seeds, desc="种子进度"):
        print(f"\n{'='*60}")
        print(f"随机种子: {seed}")
        print(f"{'='*60}")

        mean_rho, std_rho, fold_rhos = train_single_seed(
            data_path=data_path,
            random_seed=seed,
            use_scalar_mix=use_scalar_mix,
            **kwargs
        )

        all_seed_results.append({
            'seed': seed,
            'mean_rho': mean_rho,
            'within_seed_std': std_rho,
            'fold_rhos': fold_rhos
        })

        print(f"种子 {seed} 结果: {mean_rho:.4f} ± {std_rho:.4f}")

    # 计算跨种子统计量
    all_means = [r['mean_rho'] for r in all_seed_results]
    all_within_stds = [r['within_seed_std'] for r in all_seed_results]

    final_mean = np.mean(all_means)
    final_std = np.std(all_means)  # 跨种子std
    avg_within_std = np.mean(all_within_stds)  # 平均within-seed std

    # 95% 置信区间
    ci_95_lower = final_mean - 1.96 * final_std
    ci_95_upper = final_mean + 1.96 * final_std

    # 汇总结果
    summary = {
        'config': {
            'data_path': str(data_path),
            'use_scalar_mix': use_scalar_mix,
            'num_seeds': len(seeds),
            'seeds': seeds
        },
        'statistics': {
            'mean_rho': final_mean,
            'across_seed_std': final_std,
            'avg_within_seed_std': avg_within_std,
            'ci_95_lower': ci_95_lower,
            'ci_95_upper': ci_95_upper,
            'min_rho': min(all_means),
            'max_rho': max(all_means)
        },
        'seed_results': all_seed_results
    }

    # 打印汇总
    print(f"\n{'='*80}")
    print("多随机种子评测最终结果")
    print(f"{'='*80}")
    print(f"\n跨{len(seeds)}个随机种子统计:")
    print(f"  Mean Val Rho: {final_mean:.4f} ± {final_std:.4f} (across-seed std)")
    print(f"  Within-seed std (平均): {avg_within_std:.4f}")
    print(f"  95% CI: [{ci_95_lower:.4f}, {ci_95_upper:.4f}]")
    print(f"  Range: [{min(all_means):.4f}, {max(all_means):.4f}]")

    print(f"\n各种子详细结果:")
    for r in all_seed_results:
        print(f"  Seed {r['seed']:4d}: {r['mean_rho']:.4f} ± {r['within_seed_std']:.4f}")

    # 保存结果
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\n结果已保存: {output_path}")

    return summary


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='多随机种子评测')
    parser.add_argument('--config', type=str, default='single_layer_topk12',
                        help='配置名称（如: single_layer_topk12, multilayer_topk12_mix）')
    parser.add_argument('--num_seeds', type=int, default=10,
                        help='随机种子数量（默认10）')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='指定随机种子列表（如: --seeds 42 123 456）')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备（cuda或cpu）')

    args = parser.parse_args()

    # 配置映射
    config_map = {
        'single_layer_topk12': {
            'data_file': 'data/single_layer_topk12_graph.pkl',
            'use_scalar_mix': False,
            'name': '单层ESM2 + TopK=12'
        },
        'multilayer_topk12_mix': {
            'data_file': 'data/multilayer_topk12_graph.pkl',
            'use_scalar_mix': True,
            'name': '多层ESM2 + ScalarMix + TopK=12'
        },
        'multilayer_full_mix': {
            'data_file': 'data/multilayer_full_graph.pkl',
            'use_scalar_mix': True,
            'name': '多层ESM2 + ScalarMix + 完整图'
        }
    }

    if args.config not in config_map:
        print(f"错误: 未知配置 '{args.config}'")
        print(f"可用配置: {list(config_map.keys())}")
        return

    config = config_map[args.config]

    # 确定随机种子
    if args.seeds:
        seeds = args.seeds
    else:
        # 默认种子
        seeds = [42, 123, 456, 789, 2023, 2024, 2025, 3407, 9527, 10086][:args.num_seeds]

    print(f"\n{'='*80}")
    print(f"配置: {config['name']}")
    print(f"{'='*80}\n")

    # 运行评测
    output_path = f"results/multi_seed/{args.config}_seeds{len(seeds)}.json"

    results = multi_seed_evaluation(
        data_path=config['data_file'],
        seeds=seeds,
        use_scalar_mix=config['use_scalar_mix'],
        output_path=output_path,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.3,
        batch_size=8,
        num_epochs=150,
        lr=0.001,
        patience=30,
        device=args.device
    )

    print(f"\n✅ 多随机种子评测完成！")


if __name__ == '__main__':
    main()
