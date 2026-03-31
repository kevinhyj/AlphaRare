#!/usr/bin/env python3
"""
多随机种子实验：测试1-Layer vs 2-Layer GNN的稳定性

测试不同随机种子下，2层相比1层的提升是否稳定
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from scipy.stats import spearmanr, pearsonr
from pathlib import Path
import json
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt

from gnn_models import AF3_GNN, count_parameters


class GraphDataset(Dataset):
    """图数据集"""
    def __init__(self, graph_data_list, indices):
        self.graphs = [graph_data_list[i] for i in indices]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        node_features = torch.FloatTensor(graph['node_features'])
        edge_features = torch.FloatTensor(graph['edge_features'])
        label = torch.FloatTensor([graph['label']])
        return node_features, edge_features, label


def collate_fn(batch):
    """自定义collate函数，处理不同大小的图"""
    node_features_list = [item[0] for item in batch]
    edge_features_list = [item[1] for item in batch]
    labels = torch.stack([item[2] for item in batch])

    max_num_nodes = max([nf.shape[0] for nf in node_features_list])

    padded_nodes = []
    padded_edges = []

    for node_feat, edge_feat in zip(node_features_list, edge_features_list):
        num_nodes = node_feat.shape[0]
        node_dim = node_feat.shape[1]
        edge_dim = edge_feat.shape[2]

        padded_node = torch.zeros(max_num_nodes, node_dim)
        padded_node[:num_nodes, :] = node_feat
        padded_nodes.append(padded_node)

        padded_edge = torch.zeros(max_num_nodes, max_num_nodes, edge_dim)
        padded_edge[:num_nodes, :num_nodes, :] = edge_feat
        padded_edges.append(padded_edge)

    padded_nodes = torch.stack(padded_nodes)
    padded_edges = torch.stack(padded_edges)

    return padded_nodes, padded_edges, labels


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    predictions = []
    targets = []

    for node_feat, edge_feat, labels in dataloader:
        node_feat = node_feat.to(device)
        edge_feat = edge_feat.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        output = model(node_feat, edge_feat)
        loss = criterion(output, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        predictions.append(output.detach().cpu().numpy())
        targets.append(labels.cpu().numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    avg_loss = total_loss / len(targets)
    spearman = spearmanr(predictions, targets)[0]

    return avg_loss, spearman


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for node_feat, edge_feat, labels in dataloader:
            node_feat = node_feat.to(device)
            edge_feat = edge_feat.to(device)
            labels = labels.to(device)

            output = model(node_feat, edge_feat)
            loss = criterion(output, labels)

            total_loss += loss.item() * len(labels)
            predictions.append(output.cpu().numpy())
            targets.append(labels.cpu().numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    avg_loss = total_loss / len(targets)
    spearman = spearmanr(predictions, targets)[0]

    return avg_loss, spearman


def train_single_seed(model_class, model_params, graph_data_list,
                     random_seed, n_splits=5, n_epochs=150,
                     batch_size=4, learning_rate=0.0005,
                     weight_decay=1e-4, patience=30):
    """
    单个随机种子的训练

    返回5-fold的平均和标准差
    """
    # 设置随机种子
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_seed)

    fold_results = []
    indices = np.arange(len(graph_data_list))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(indices)):
        # 准备数据
        train_dataset = GraphDataset(graph_data_list, train_idx)
        val_dataset = GraphDataset(graph_data_list, val_idx)

        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                 shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size,
                               shuffle=False, collate_fn=collate_fn)

        # 创建模型
        model = model_class(**model_params).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        # 训练
        best_val_spearman = -np.inf
        patience_counter = 0

        for epoch in range(n_epochs):
            train_loss, train_spearman = train_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_spearman = evaluate(
                model, val_loader, criterion, device
            )

            if val_spearman > best_val_spearman:
                best_val_spearman = val_spearman
                patience_counter = 0
                # 保存最佳状态
                best_state = {
                    'train_spearman': train_spearman,
                    'val_spearman': val_spearman
                }
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        fold_results.append(best_state)

    # 计算平均和标准差
    train_spearmans = [r['train_spearman'] for r in fold_results]
    val_spearmans = [r['val_spearman'] for r in fold_results]

    return {
        'train_mean': np.mean(train_spearmans),
        'train_std': np.std(train_spearmans),
        'val_mean': np.mean(val_spearmans),
        'val_std': np.std(val_spearmans),
        'fold_results': fold_results
    }


def main():
    print("=" * 70)
    print("多随机种子实验：1-Layer vs 2-Layer GNN")
    print("=" * 70)

    # 加载图数据
    print("\n=== 加载图数据 ===")
    with open('data/af3_graph_data.pkl', 'rb') as f:
        graph_data_list = pickle.load(f)
    print(f"加载了 {len(graph_data_list)} 个图")

    # 测试的随机种子
    seeds = [42, 2024, 123, 456, 789]
    print(f"\n测试随机种子: {seeds}")

    # 模型参数
    gnn1_params = {
        'node_dim': 384,
        'edge_dim': 128,
        'hidden_dim': 256,
        'num_gnn_layers': 1,
        'dropout': 0.4,
        'mlp_dims': [128, 64]
    }

    gnn2_params = {
        'node_dim': 384,
        'edge_dim': 128,
        'hidden_dim': 256,
        'num_gnn_layers': 2,
        'dropout': 0.4,
        'mlp_dims': [128, 64]
    }

    # 存储结果
    all_results = {
        '1-Layer': [],
        '2-Layer': []
    }

    # 逐种子实验
    for seed in seeds:
        print(f"\n{'='*70}")
        print(f"随机种子: {seed}")
        print(f"{'='*70}")

        # 1-Layer GNN
        print("\n训练 1-Layer GNN...")
        result_1layer = train_single_seed(
            AF3_GNN, gnn1_params, graph_data_list, seed
        )
        all_results['1-Layer'].append(result_1layer)
        print(f"1-Layer: Val={result_1layer['val_mean']:.3f} ± {result_1layer['val_std']:.3f}")

        # 2-Layer GNN
        print("\n训练 2-Layer GNN...")
        result_2layer = train_single_seed(
            AF3_GNN, gnn2_params, graph_data_list, seed
        )
        all_results['2-Layer'].append(result_2layer)
        print(f"2-Layer: Val={result_2layer['val_mean']:.3f} ± {result_2layer['val_std']:.3f}")

        # 对比
        improvement = result_2layer['val_mean'] - result_1layer['val_mean']
        print(f"\n提升: {improvement:+.3f} ({'✅' if improvement > 0 else '❌'})")

    # 保存结果
    output_dir = Path('results/multi_seed')
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'multi_seed_results.json', 'w') as f:
        json.dump({
            'seeds': seeds,
            'results': all_results
        }, f, indent=2)

    # ========== 分析结果 ==========
    print("\n" + "=" * 70)
    print("汇总分析")
    print("=" * 70)

    # 创建对比表
    comparison_data = []
    for i, seed in enumerate(seeds):
        result_1 = all_results['1-Layer'][i]
        result_2 = all_results['2-Layer'][i]
        improvement = result_2['val_mean'] - result_1['val_mean']

        comparison_data.append({
            'Seed': seed,
            '1-Layer Val': f"{result_1['val_mean']:.3f}",
            '2-Layer Val': f"{result_2['val_mean']:.3f}",
            'Improvement': f"{improvement:+.3f}",
            'Better': '2-Layer' if improvement > 0 else '1-Layer'
        })

    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + comparison_df.to_string(index=False))

    comparison_df.to_csv(output_dir / 'seed_comparison.csv', index=False)

    # 统计分析
    print("\n" + "=" * 70)
    print("统计分析")
    print("=" * 70)

    val_1layers = [r['val_mean'] for r in all_results['1-Layer']]
    val_2layers = [r['val_mean'] for r in all_results['2-Layer']]
    improvements = [val_2layers[i] - val_1layers[i] for i in range(len(seeds))]

    print(f"\n1-Layer平均: {np.mean(val_1layers):.3f} ± {np.std(val_1layers):.3f}")
    print(f"2-Layer平均: {np.mean(val_2layers):.3f} ± {np.std(val_2layers):.3f}")
    print(f"\n平均提升: {np.mean(improvements):.3f} ± {np.std(improvements):.3f}")
    print(f"中位数提升: {np.median(improvements):.3f}")
    print(f"最小提升: {np.min(improvements):.3f}")
    print(f"最大提升: {np.max(improvements):.3f}")

    # 统计2层胜率
    wins = sum(1 for imp in improvements if imp > 0)
    print(f"\n2-Layer胜率: {wins}/{len(seeds)} ({wins/len(seeds)*100:.1f}%)")

    # 配对t检验
    from scipy.stats import ttest_rel
    t_stat, p_value = ttest_rel(val_2layers, val_1layers)
    print(f"\n配对t检验:")
    print(f"  t统计量: {t_stat:.3f}")
    print(f"  p值: {p_value:.4f}")
    if p_value < 0.05:
        print(f"  结论: 2层显著优于1层 (p < 0.05) ✅")
    else:
        print(f"  结论: 差异不显著 (p >= 0.05) ⚠️")

    # ========== 可视化 ==========
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：逐种子对比
    x = np.arange(len(seeds))
    width = 0.35

    axes[0].bar(x - width/2, val_1layers, width, label='1-Layer', alpha=0.8, color='#1f77b4')
    axes[0].bar(x + width/2, val_2layers, width, label='2-Layer', alpha=0.8, color='#ff7f0e')

    axes[0].set_xlabel('Random Seed', fontweight='bold')
    axes[0].set_ylabel('Validation Spearman', fontweight='bold')
    axes[0].set_title('1-Layer vs 2-Layer across Seeds', fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seeds)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.8)

    # 右图：提升分布
    colors = ['green' if imp > 0 else 'red' for imp in improvements]
    axes[1].bar(x, improvements, color=colors, alpha=0.7, edgecolor='black')

    axes[1].set_xlabel('Random Seed', fontweight='bold')
    axes[1].set_ylabel('Improvement (2-Layer - 1-Layer)', fontweight='bold')
    axes[1].set_title('Performance Improvement by Seed', fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(seeds)
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=1.5)
    axes[1].grid(True, alpha=0.3, axis='y')

    # 添加平均线
    mean_improvement = np.mean(improvements)
    axes[1].axhline(y=mean_improvement, color='blue', linestyle='--',
                    linewidth=2, label=f'Mean: {mean_improvement:.3f}')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'multi_seed_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n结果已保存到 {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
