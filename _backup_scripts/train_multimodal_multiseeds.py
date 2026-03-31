#!/usr/bin/env python3
"""
多随机种子实验：验证多模态模型的稳定性

测试三种节点特征：
1. AF3_Single (384D) + AF3_Pair
2. ESM2 (1280D) + AF3_Pair
3. ESM2+AF3_Single (1664D) + AF3_Pair
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from scipy.stats import spearmanr, ttest_rel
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
    """自定义collate函数"""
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
    """单个随机种子的训练"""
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_seed)

    fold_results = []
    indices = np.arange(len(graph_data_list))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(indices)):
        train_dataset = GraphDataset(graph_data_list, train_idx)
        val_dataset = GraphDataset(graph_data_list, val_idx)

        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                 shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size,
                               shuffle=False, collate_fn=collate_fn)

        model = model_class(**model_params).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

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
                best_state = {
                    'train_spearman': train_spearman,
                    'val_spearman': val_spearman
                }
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        fold_results.append(best_state)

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
    print("多随机种子实验：多模态GNN")
    print("=" * 70)

    # 测试的随机种子
    seeds = [42, 2024, 123, 456, 789]
    print(f"\n测试随机种子: {seeds}")

    # 加载数据
    print("\n=== 加载图数据 ===")
    with open('data/af3_graph_data.pkl', 'rb') as f:
        graph_data_af3 = pickle.load(f)
    with open('data/esm2_af3pair_graph_data.pkl', 'rb') as f:
        graph_data_esm2 = pickle.load(f)
    with open('data/combined_af3pair_graph_data.pkl', 'rb') as f:
        graph_data_combined = pickle.load(f)

    print(f"AF3: {len(graph_data_af3)} 个图")
    print(f"ESM2: {len(graph_data_esm2)} 个图")
    print(f"Combined: {len(graph_data_combined)} 个图")

    # 模型配置
    models_config = {
        'AF3_Single': {
            'data': graph_data_af3,
            'params': {
                'node_dim': 384,
                'edge_dim': 128,
                'hidden_dim': 256,
                'num_gnn_layers': 2,
                'dropout': 0.4,
                'mlp_dims': [128, 64]
            }
        },
        'ESM2': {
            'data': graph_data_esm2,
            'params': {
                'node_dim': 1280,
                'edge_dim': 128,
                'hidden_dim': 256,
                'num_gnn_layers': 2,
                'dropout': 0.4,
                'mlp_dims': [128, 64]
            }
        },
        'Combined': {
            'data': graph_data_combined,
            'params': {
                'node_dim': 1664,
                'edge_dim': 128,
                'hidden_dim': 256,
                'num_gnn_layers': 2,
                'dropout': 0.4,
                'mlp_dims': [128, 64]
            }
        }
    }

    # 存储所有结果
    all_results = {model_name: [] for model_name in models_config.keys()}

    # 逐模型、逐种子实验
    for model_name, config in models_config.items():
        print(f"\n{'='*70}")
        print(f"模型: {model_name}")
        print(f"{'='*70}")

        for seed in seeds:
            print(f"\n随机种子: {seed}")

            result = train_single_seed(
                AF3_GNN,
                config['params'],
                config['data'],
                seed
            )

            all_results[model_name].append(result)
            print(f"  Val={result['val_mean']:.3f} ± {result['val_std']:.3f}")

    # 保存结果
    output_dir = Path('results/multimodal_multiseed')
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'multiseed_results.json', 'w') as f:
        json.dump({
            'seeds': seeds,
            'results': all_results
        }, f, indent=2)

    # ========== 分析结果 ==========
    print("\n" + "=" * 70)
    print("汇总分析")
    print("=" * 70)

    # 对每个模型统计
    summary_data = []
    for model_name in models_config.keys():
        val_means = [r['val_mean'] for r in all_results[model_name]]
        val_stds = [r['val_std'] for r in all_results[model_name]]

        summary_data.append({
            'Model': model_name,
            'Val Mean (across seeds)': f"{np.mean(val_means):.3f}",
            'Val Std (across seeds)': f"{np.std(val_means):.3f}",
            'Min': f"{np.min(val_means):.3f}",
            'Max': f"{np.max(val_means):.3f}",
            'Avg Fold Std': f"{np.mean(val_stds):.3f}"
        })

    summary_df = pd.DataFrame(summary_data)
    print("\n" + summary_df.to_string(index=False))
    summary_df.to_csv(output_dir / 'model_summary.csv', index=False)

    # 逐种子对比
    print("\n" + "=" * 70)
    print("逐种子对比")
    print("=" * 70)

    seed_comparison = []
    for i, seed in enumerate(seeds):
        row = {'Seed': seed}
        for model_name in models_config.keys():
            val = all_results[model_name][i]['val_mean']
            row[model_name] = f"{val:.3f}"
        seed_comparison.append(row)

    seed_df = pd.DataFrame(seed_comparison)
    print("\n" + seed_df.to_string(index=False))
    seed_df.to_csv(output_dir / 'seed_comparison.csv', index=False)

    # 统计检验：ESM2 vs AF3_Single
    print("\n" + "=" * 70)
    print("统计检验: ESM2 vs AF3_Single")
    print("=" * 70)

    esm2_vals = [r['val_mean'] for r in all_results['ESM2']]
    af3_vals = [r['val_mean'] for r in all_results['AF3_Single']]
    combined_vals = [r['val_mean'] for r in all_results['Combined']]

    # ESM2 vs AF3
    t_stat, p_value = ttest_rel(esm2_vals, af3_vals)
    print(f"\nESM2 vs AF3_Single:")
    print(f"  ESM2平均: {np.mean(esm2_vals):.3f} ± {np.std(esm2_vals):.3f}")
    print(f"  AF3平均: {np.mean(af3_vals):.3f} ± {np.std(af3_vals):.3f}")
    print(f"  差异: {np.mean(esm2_vals) - np.mean(af3_vals):+.3f}")
    print(f"  配对t检验: t={t_stat:.3f}, p={p_value:.4f}")
    if p_value < 0.05:
        print(f"  结论: ESM2显著优于AF3 (p < 0.05) ✅")
    else:
        print(f"  结论: 差异不显著 (p >= 0.05) ⚠️")

    # ESM2 vs Combined
    t_stat2, p_value2 = ttest_rel(esm2_vals, combined_vals)
    print(f"\nESM2 vs Combined:")
    print(f"  ESM2平均: {np.mean(esm2_vals):.3f} ± {np.std(esm2_vals):.3f}")
    print(f"  Combined平均: {np.mean(combined_vals):.3f} ± {np.std(combined_vals):.3f}")
    print(f"  差异: {np.mean(esm2_vals) - np.mean(combined_vals):+.3f}")
    print(f"  配对t检验: t={t_stat2:.3f}, p={p_value2:.4f}")
    if p_value2 < 0.05:
        print(f"  结论: ESM2显著优于Combined (p < 0.05) ✅")
    else:
        print(f"  结论: 差异不显著 (p >= 0.05) ⚠️")

    # ========== 可视化 ==========
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：逐种子对比
    x = np.arange(len(seeds))
    width = 0.25

    for i, model_name in enumerate(models_config.keys()):
        vals = [r['val_mean'] for r in all_results[model_name]]
        axes[0].bar(x + i*width - width, vals, width, label=model_name, alpha=0.8)

    axes[0].set_xlabel('Random Seed', fontweight='bold')
    axes[0].set_ylabel('Validation Spearman', fontweight='bold')
    axes[0].set_title('Multi-Modal GNN across Seeds', fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seeds)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.8)

    # 右图：箱线图
    data_for_box = [
        [r['val_mean'] for r in all_results['AF3_Single']],
        [r['val_mean'] for r in all_results['ESM2']],
        [r['val_mean'] for r in all_results['Combined']]
    ]

    bp = axes[1].boxplot(data_for_box, labels=['AF3_Single', 'ESM2', 'Combined'],
                         patch_artist=True, showmeans=True)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    axes[1].set_ylabel('Validation Spearman', fontweight='bold')
    axes[1].set_title('Distribution across Seeds', fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.8)

    plt.tight_layout()
    plt.savefig(output_dir / 'multiseed_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n结果已保存到 {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
