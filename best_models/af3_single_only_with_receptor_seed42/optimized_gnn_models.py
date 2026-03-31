"""
优化的GNN模型

包含两个关键优化：
1. ESM2 Scalar Mix：可学习的层加权
2. Top-K边选择：稀疏图结构

作者：Claude Code
日期：2025-11-11
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ScalarMix(nn.Module):
    """
    可学习的层混合（Scalar Mix）

    对多层ESM2 embeddings进行加权组合
    参考：ELMo, BERT等预训练模型的层混合策略
    """

    def __init__(self, num_layers, dropout=0.1):
        """
        Args:
            num_layers: 层数（例如8层）
            dropout: dropout概率
        """
        super().__init__()
        self.num_layers = num_layers

        # 可学习的层权重（初始化为均匀）
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))

        # Dropout用于正则化
        self.dropout = nn.Dropout(dropout)

        # 可选的gamma缩放参数
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, layer_representations):
        """
        Args:
            layer_representations: list of (batch, seq_len, hidden_dim)
                                   或 (batch, seq_len, num_layers, hidden_dim)

        Returns:
            mixed: (batch, seq_len, hidden_dim)
        """
        # 堆叠所有层: (batch, seq_len, num_layers, hidden_dim)
        if isinstance(layer_representations, list):
            stacked = torch.stack(layer_representations, dim=2)
        else:
            stacked = layer_representations

        # 计算softmax权重
        weights = F.softmax(self.layer_weights, dim=0)  # (num_layers,)

        # 加权求和: (batch, seq_len, hidden_dim)
        # weights: (num_layers,) -> (1, 1, num_layers, 1)
        weights = weights.view(1, 1, -1, 1)
        mixed = (stacked * weights).sum(dim=2)

        # 缩放和dropout
        mixed = self.gamma * mixed
        mixed = self.dropout(mixed)

        return mixed

    def get_layer_weights(self):
        """返回归一化的层权重（用于分析）"""
        return F.softmax(self.layer_weights, dim=0).detach().cpu().numpy()


class EdgeConditionedGraphConv(nn.Module):
    """
    边条件图卷积层（支持稀疏边）

    消息传递公式：
    h_i' = W_self * h_i + Σ_{j ∈ N(i)} ( α_ij * W_msg * [h_j || e_ij] )
    """

    def __init__(self, node_dim, edge_dim, out_dim, dropout=0.3):
        super().__init__()

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.out_dim = out_dim

        # 自环变换
        self.W_self = nn.Linear(node_dim, out_dim)

        # 消息变换 [h_j || e_ij]
        self.W_msg = nn.Linear(node_dim + edge_dim, out_dim)

        # 注意力机制 (h_i, h_j, e_ij) -> scalar
        self.attention = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(self, node_features, edge_index, edge_features, num_edges_per_sample=None):
        """
        Args:
            node_features: (batch, seq_len, node_dim)
            edge_index: (batch, 2, num_edges) - [源节点, 目标节点]
            edge_features: (batch, num_edges, edge_dim)
            num_edges_per_sample: (batch,) - 每个样本的实际边数（用于处理padding）

        Returns:
            updated: (batch, seq_len, out_dim)
        """
        batch_size, seq_len, _ = node_features.shape

        # 自环变换
        self_out = self.W_self(node_features)  # (batch, seq_len, out_dim)

        # 消息传递
        aggregated = torch.zeros(batch_size, seq_len, self.out_dim, device=node_features.device)

        for b in range(batch_size):
            # 获取该样本的实际边数
            if num_edges_per_sample is not None:
                actual_num_edges = num_edges_per_sample[b].item()
                src_nodes = edge_index[b, 0, :actual_num_edges]  # (actual_num_edges,)
                tgt_nodes = edge_index[b, 1, :actual_num_edges]  # (actual_num_edges,)
                edges = edge_features[b, :actual_num_edges]  # (actual_num_edges, edge_dim)
            else:
                src_nodes = edge_index[b, 0]  # (num_edges,)
                tgt_nodes = edge_index[b, 1]  # (num_edges,)
                edges = edge_features[b]  # (num_edges, edge_dim)

            if len(src_nodes) == 0:
                continue  # 跳过没有边的样本

            # 提取节点特征
            h_src = node_features[b, src_nodes]  # (num_edges, node_dim)
            h_tgt = node_features[b, tgt_nodes]  # (num_edges, node_dim)

            # 计算注意力权重
            attn_input = torch.cat([h_tgt, h_src, edges], dim=-1)  # (num_edges, 2*node_dim+edge_dim)
            attn_scores = self.attention(attn_input).squeeze(-1)  # (num_edges,)

            # 对每个目标节点的邻居进行softmax
            attn_weights = torch.zeros_like(attn_scores)
            for i in range(seq_len):
                mask = (tgt_nodes == i)
                if mask.sum() > 0:
                    attn_weights[mask] = F.softmax(attn_scores[mask], dim=0)

            # 消息: [h_src || e_ij]
            messages = self.W_msg(torch.cat([h_src, edges], dim=-1))  # (num_edges, out_dim)

            # 加权聚合
            weighted_messages = messages * attn_weights.unsqueeze(-1)  # (num_edges, out_dim)

            # 聚合到目标节点
            aggregated[b].index_add_(0, tgt_nodes, weighted_messages)

        # 组合自环和邻居信息
        updated = self_out + aggregated
        updated = self.dropout(updated)
        updated = self.layer_norm(updated)
        updated = F.relu(updated)

        return updated


class OptimizedGNN(nn.Module):
    """
    优化的GNN模型

    包含：
    1. ESM2 Scalar Mix（可学习层加权）
    2. Edge-conditioned GNN（支持Top-K稀疏边）
    3. Attention pooling
    """

    def __init__(
        self,
        num_esm2_layers=8,  # ESM2层数
        esm2_dim=1280,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.3,
        use_scalar_mix=True
    ):
        super().__init__()

        self.use_scalar_mix = use_scalar_mix

        # ESM2 Scalar Mix
        if use_scalar_mix:
            self.scalar_mix = ScalarMix(num_esm2_layers, dropout=0.1)
            node_input_dim = esm2_dim
        else:
            node_input_dim = esm2_dim

        # 节点和边投影
        self.node_proj = nn.Linear(node_input_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        # GNN层
        self.gnn_layers = nn.ModuleList([
            EdgeConditionedGraphConv(hidden_dim, hidden_dim, hidden_dim, dropout)
            for _ in range(num_gnn_layers)
        ])

        # 注意力池化
        self.pool_attn = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

        # 预测头
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, node_features, edge_index, edge_features, num_edges_per_sample=None):
        """
        Args:
            node_features: (batch, seq_len, esm2_dim) 或
                          (batch, seq_len, num_layers, esm2_dim) 如果use_scalar_mix
            edge_index: (batch, 2, num_edges)
            edge_features: (batch, num_edges, edge_dim)
            num_edges_per_sample: (batch,) - 每个样本的实际边数（可选，用于处理padding）

        Returns:
            prediction: (batch, 1)
        """
        # 1. ESM2 Scalar Mix（如果启用）
        if self.use_scalar_mix:
            # node_features: (batch, seq_len, num_layers, esm2_dim)
            node_features = self.scalar_mix(node_features)  # (batch, seq_len, esm2_dim)

        # 2. 投影
        node_h = self.node_proj(node_features)  # (batch, seq_len, hidden_dim)
        edge_h = self.edge_proj(edge_features)  # (batch, num_edges, hidden_dim)

        # 3. GNN层
        for gnn_layer in self.gnn_layers:
            node_h = gnn_layer(node_h, edge_index, edge_h, num_edges_per_sample)

        # 4. 注意力池化
        attn_scores = self.pool_attn(node_h).squeeze(-1)  # (batch, seq_len)
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, seq_len)

        graph_emb = (node_h * attn_weights.unsqueeze(-1)).sum(dim=1)  # (batch, hidden_dim)

        # 5. 预测
        prediction = self.mlp(graph_emb)  # (batch, 1)

        return prediction

    def get_layer_weights(self):
        """获取scalar mix的层权重（用于分析）"""
        if self.use_scalar_mix:
            return self.scalar_mix.get_layer_weights()
        else:
            return None

    def freeze_projections(self):
        """冻结投影层（用于few-shot learning）"""
        for param in self.node_proj.parameters():
            param.requires_grad = False
        for param in self.edge_proj.parameters():
            param.requires_grad = False

    def freeze_gnn(self):
        """冻结投影层和GNN层，只训练MLP（用于极小样本）"""
        self.freeze_projections()
        for param in self.gnn_layers.parameters():
            param.requires_grad = False


if __name__ == '__main__':
    # 测试
    print("测试 Optimized GNN...")

    batch_size = 2
    seq_len = 100
    num_edges = 400
    num_layers = 8

    # 测试Scalar Mix
    print("\n1. 测试 Scalar Mix")
    scalar_mix = ScalarMix(num_layers=num_layers)
    layer_reps = [torch.randn(batch_size, seq_len, 1280) for _ in range(num_layers)]
    mixed = scalar_mix(layer_reps)
    print(f"  输入: {num_layers} x {layer_reps[0].shape}")
    print(f"  输出: {mixed.shape}")
    print(f"  层权重: {scalar_mix.get_layer_weights()}")

    # 测试完整模型
    print("\n2. 测试 OptimizedGNN")
    model = OptimizedGNN(
        num_esm2_layers=num_layers,
        use_scalar_mix=True,
        num_gnn_layers=2
    )

    # 多层节点特征
    node_features = torch.randn(batch_size, seq_len, num_layers, 1280)
    # 稀疏边
    edge_index = torch.randint(0, seq_len, (batch_size, 2, num_edges))
    edge_features = torch.randn(batch_size, num_edges, 128)

    prediction = model(node_features, edge_index, edge_features)
    print(f"  节点特征: {node_features.shape}")
    print(f"  边索引: {edge_index.shape}")
    print(f"  边特征: {edge_features.shape}")
    print(f"  预测输出: {prediction.shape}")

    # 参数统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  总参数: {total_params:,}")
    print(f"  可训练: {trainable_params:,}")

    print("\n✓ 测试通过!")
