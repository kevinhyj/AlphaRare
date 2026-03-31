#!/usr/bin/env python3
"""
小样本训练策略：利用ESM2和AF3的预训练知识

核心思路：
1. 冻结预训练特征（ESM2 embeddings作为节点，AF3 pair作为边）
2. 只训练轻量级的图结构学习层和预测头
3. 强正则化 + 数据增强

对比多种策略：
- Strategy 1: 全部可训练（Baseline）
- Strategy 2: 冻结embeddings，只训练GNN
- Strategy 3: 极简GNN（1层）+ 轻量预测头
- Strategy 4: 直接在冻结特征上训练浅层MLP（无GNN）
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
from pathlib import Path
import json
import pickle
from tqdm import tqdm

from gnn_models import EdgeConditionedGraphConv, count_parameters

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ========== 数据增强 ==========
class AugmentedGraphDataset(Dataset):
    """带数据增强的图数据集"""
    def __init__(self, graph_data_list, indices, augment=False, noise_level=0.1):
        self.graphs = [graph_data_list[i] for i in indices]
        self.augment = augment
        self.noise_level = noise_level

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        node_features = torch.FloatTensor(graph['node_features'])
        edge_features = torch.FloatTensor(graph['edge_features'])
        label = torch.FloatTensor([graph['label']])

        # 训练时数据增强
        if self.augment:
            # 添加高斯噪声（模拟测量误差）
            node_features = node_features + torch.randn_like(node_features) * self.noise_level * node_features.std()
            edge_features = edge_features + torch.randn_like(edge_features) * self.noise_level * edge_features.std()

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


# ========== 模型定义 ==========

class AttentionPooling(nn.Module):
    """注意力池化"""
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        attn_scores = self.attention(x).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)
        return pooled


class Strategy1_FullTrainable(nn.Module):
    """策略1: 全部可训练（Baseline）"""
    def __init__(self, node_dim=1280, edge_dim=128, hidden_dim=256,
                 num_gnn_layers=2, dropout=0.5):
        super(Strategy1_FullTrainable, self).__init__()

        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        self.gnn_layers = nn.ModuleList([
            EdgeConditionedGraphConv(hidden_dim, hidden_dim, hidden_dim, dropout)
            for _ in range(num_gnn_layers)
        ])

        self.attention_pool = AttentionPooling(hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, node_features, edge_features):
        node_features = F.relu(self.node_proj(node_features))
        edge_features = F.relu(self.edge_proj(edge_features))

        for gnn_layer in self.gnn_layers:
            node_features = gnn_layer(node_features, edge_features)

        graph_repr = self.attention_pool(node_features)
        output = self.mlp(graph_repr)
        return output


class Strategy2_FrozenEmbeddings(nn.Module):
    """策略2: 冻结embeddings投影，只训练GNN"""
    def __init__(self, node_dim=1280, edge_dim=128, hidden_dim=256,
                 num_gnn_layers=2, dropout=0.5):
        super(Strategy2_FrozenEmbeddings, self).__init__()

        # 投影层（将被冻结）
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        # GNN层（可训练）
        self.gnn_layers = nn.ModuleList([
            EdgeConditionedGraphConv(hidden_dim, hidden_dim, hidden_dim, dropout)
            for _ in range(num_gnn_layers)
        ])

        self.attention_pool = AttentionPooling(hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def freeze_projections(self):
        """冻结投影层"""
        for param in self.node_proj.parameters():
            param.requires_grad = False
        for param in self.edge_proj.parameters():
            param.requires_grad = False

    def forward(self, node_features, edge_features):
        node_features = F.relu(self.node_proj(node_features))
        edge_features = F.relu(self.edge_proj(edge_features))

        for gnn_layer in self.gnn_layers:
            node_features = gnn_layer(node_features, edge_features)

        graph_repr = self.attention_pool(node_features)
        output = self.mlp(graph_repr)
        return output


class Strategy3_MinimalGNN(nn.Module):
    """策略3: 极简GNN（1层）+ 轻量预测头"""
    def __init__(self, node_dim=1280, edge_dim=128, hidden_dim=128,
                 dropout=0.5):
        super(Strategy3_MinimalGNN, self).__init__()

        # 降低hidden_dim减少参数
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        # 只1层GNN
        self.gnn = EdgeConditionedGraphConv(hidden_dim, hidden_dim, hidden_dim, dropout)

        self.attention_pool = AttentionPooling(hidden_dim)

        # 极简MLP
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def freeze_projections(self):
        for param in self.node_proj.parameters():
            param.requires_grad = False
        for param in self.edge_proj.parameters():
            param.requires_grad = False

    def forward(self, node_features, edge_features):
        node_features = F.relu(self.node_proj(node_features))
        edge_features = F.relu(self.edge_proj(edge_features))

        node_features = self.gnn(node_features, edge_features)

        graph_repr = self.attention_pool(node_features)
        output = self.mlp(graph_repr)
        return output


class Strategy4_DirectMLP(nn.Module):
    """策略4: 直接在冻结特征上训练MLP（无GNN）"""
    def __init__(self, node_dim=1280, edge_dim=128, dropout=0.5):
        super(Strategy4_DirectMLP, self).__init__()

        # 简单聚合：mean pooling节点 + mean pooling边
        # 输出维度：node_dim + edge_dim
        self.mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, node_features, edge_features):
        # Mean pooling
        node_pooled = torch.mean(node_features, dim=1)  # (batch, node_dim)
        edge_pooled = torch.mean(edge_features, dim=(1, 2))  # (batch, edge_dim)

        # 拼接
        features = torch.cat([node_pooled, edge_pooled], dim=-1)

        output = self.mlp(features)
        return output


# ========== 训练和评估 ==========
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

        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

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


def train_with_cv(model_class, model_name, graph_data_list, model_params,
                  freeze_projections=False, use_augmentation=False,
                  n_splits=5, n_epochs=200, batch_size=4, learning_rate=0.001,
                  weight_decay=1e-3, patience=40):
    """交叉验证训练"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    print(f"冻结投影层: {freeze_projections}")
    print(f"数据增强: {use_augmentation}")

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    fold_results = []
    indices = np.arange(len(graph_data_list))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(indices)):
        print(f"\nFold {fold + 1}/{n_splits}")

        # 准备数据（训练集使用增强）
        train_dataset = AugmentedGraphDataset(
            graph_data_list, train_idx,
            augment=use_augmentation,
            noise_level=0.05
        )
        val_dataset = AugmentedGraphDataset(
            graph_data_list, val_idx,
            augment=False
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                 shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size,
                               shuffle=False, collate_fn=collate_fn)

        # 创建模型
        model = model_class(**model_params).to(device)

        # 冻结投影层（如果需要）
        if freeze_projections and hasattr(model, 'freeze_projections'):
            model.freeze_projections()

        if fold == 0:
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            print(f"总参数: {total_params:,}")
            print(f"可训练参数: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")

        criterion = nn.MSELoss()

        # 只优化可训练参数
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)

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

            if (epoch + 1) % 50 == 0:
                print(f"  Epoch {epoch+1}: Train={train_spearman:.3f}, Val={val_spearman:.3f}")

            if patience_counter >= patience:
                break

        fold_results.append(best_state)
        print(f"  最佳结果: Train={best_state['train_spearman']:.3f}, Val={best_state['val_spearman']:.3f}")

    train_spearmans = [r['train_spearman'] for r in fold_results]
    val_spearmans = [r['val_spearman'] for r in fold_results]

    print(f"\n{model_name} - 汇总:")
    print(f"  训练集: {np.mean(train_spearmans):.3f} ± {np.std(train_spearmans):.3f}")
    print(f"  验证集: {np.mean(val_spearmans):.3f} ± {np.std(val_spearmans):.3f}")

    return {
        'val_mean': np.mean(val_spearmans),
        'val_std': np.std(val_spearmans),
        'train_mean': np.mean(train_spearmans),
        'train_std': np.std(train_spearmans)
    }


def main():
    print("=" * 70)
    print("小样本训练策略对比")
    print("=" * 70)

    # 加载数据
    with open('data/esm2_af3pair_graph_data.pkl', 'rb') as f:
        graph_data = pickle.load(f)
    print(f"\n加载了 {len(graph_data)} 个图")

    results = {}

    # ========== 策略1: 全部可训练（Baseline） ==========
    print("\n" + "=" * 70)
    print("策略1: 全部可训练（Baseline）")
    print("=" * 70)
    results['Strategy1_Full'] = train_with_cv(
        Strategy1_FullTrainable,
        "Strategy1_Full",
        graph_data,
        {'node_dim': 1280, 'edge_dim': 128, 'hidden_dim': 256, 'num_gnn_layers': 2, 'dropout': 0.5},
        freeze_projections=False,
        use_augmentation=False
    )

    # ========== 策略2: 冻结embeddings投影 ==========
    print("\n" + "=" * 70)
    print("策略2: 冻结embeddings投影")
    print("=" * 70)
    results['Strategy2_Frozen'] = train_with_cv(
        Strategy2_FrozenEmbeddings,
        "Strategy2_Frozen",
        graph_data,
        {'node_dim': 1280, 'edge_dim': 128, 'hidden_dim': 256, 'num_gnn_layers': 2, 'dropout': 0.5},
        freeze_projections=True,
        use_augmentation=False
    )

    # ========== 策略3: 极简GNN + 冻结投影 ==========
    print("\n" + "=" * 70)
    print("策略3: 极简GNN（1层）+ 冻结投影")
    print("=" * 70)
    results['Strategy3_Minimal'] = train_with_cv(
        Strategy3_MinimalGNN,
        "Strategy3_Minimal",
        graph_data,
        {'node_dim': 1280, 'edge_dim': 128, 'hidden_dim': 128, 'dropout': 0.5},
        freeze_projections=True,
        use_augmentation=False
    )

    # ========== 策略4: 直接MLP（无GNN） ==========
    print("\n" + "=" * 70)
    print("策略4: 直接MLP（无GNN）")
    print("=" * 70)
    results['Strategy4_MLP'] = train_with_cv(
        Strategy4_DirectMLP,
        "Strategy4_MLP",
        graph_data,
        {'node_dim': 1280, 'edge_dim': 128, 'dropout': 0.5},
        freeze_projections=False,
        use_augmentation=False
    )

    # ========== 策略3 + 数据增强 ==========
    print("\n" + "=" * 70)
    print("策略3 + 数据增强")
    print("=" * 70)
    results['Strategy3_Augmented'] = train_with_cv(
        Strategy3_MinimalGNN,
        "Strategy3_Augmented",
        graph_data,
        {'node_dim': 1280, 'edge_dim': 128, 'hidden_dim': 128, 'dropout': 0.5},
        freeze_projections=True,
        use_augmentation=True
    )

    # ========== 汇总对比 ==========
    print("\n" + "=" * 70)
    print("最终对比")
    print("=" * 70)

    comparison_df = pd.DataFrame([
        {
            'Strategy': name,
            'Val Spearman': f"{res['val_mean']:.3f} ± {res['val_std']:.3f}",
            'Train Spearman': f"{res['train_mean']:.3f} ± {res['train_std']:.3f}",
            'Val Mean': res['val_mean']
        }
        for name, res in results.items()
    ])

    comparison_df = comparison_df.sort_values('Val Mean', ascending=False)
    print("\n" + comparison_df[['Strategy', 'Val Spearman', 'Train Spearman']].to_string(index=False))

    # 保存结果
    output_dir = Path('results/few_shot')
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(output_dir / 'strategy_comparison.csv', index=False)

    with open(output_dir / 'few_shot_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n结果已保存到 {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
