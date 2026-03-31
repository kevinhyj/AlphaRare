#!/usr/bin/env python3
"""
图神经网络模型定义

实现带边特征的图卷积层 + 注意力池化
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class EdgeConditionedGraphConv(nn.Module):
    """
    带边特征的图卷积层

    消息传递公式：
        h_i' = W_self * h_i + sum_j ( alpha_ij * W_msg * [h_j || e_ij] )

    其中：
    - h_i, h_j 是节点特征
    - e_ij 是边特征
    - alpha_ij 是注意力权重（通过h_i, h_j, e_ij计算）
    - || 表示拼接
    """
    def __init__(self, node_dim, edge_dim, out_dim, dropout=0.3):
        super(EdgeConditionedGraphConv, self).__init__()

        # 自环变换
        self.W_self = nn.Linear(node_dim, out_dim)

        # 消息变换 (node + edge)
        self.W_msg = nn.Linear(node_dim + edge_dim, out_dim)

        # 注意力权重计算
        self.attention = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(self, node_features, edge_features):
        """
        Args:
            node_features: (batch, num_nodes, node_dim)
            edge_features: (batch, num_nodes, num_nodes, edge_dim)

        Returns:
            updated_nodes: (batch, num_nodes, out_dim)
        """
        batch_size, num_nodes, node_dim = node_features.shape

        # 自环部分
        self_msg = self.W_self(node_features)  # (batch, num_nodes, out_dim)

        # 邻居消息聚合
        # 扩展维度以便broadcast
        node_i = node_features.unsqueeze(2)  # (batch, num_nodes, 1, node_dim)
        node_j = node_features.unsqueeze(1)  # (batch, 1, num_nodes, node_dim)

        # 拼接：[h_i, h_j, e_ij]
        node_i_expand = node_i.expand(-1, -1, num_nodes, -1)  # (batch, num_nodes, num_nodes, node_dim)
        node_j_expand = node_j.expand(-1, num_nodes, -1, -1)  # (batch, num_nodes, num_nodes, node_dim)

        # 计算注意力权重
        attn_input = torch.cat([node_i_expand, node_j_expand, edge_features], dim=-1)
        # (batch, num_nodes, num_nodes, 2*node_dim + edge_dim)

        attn_scores = self.attention(attn_input).squeeze(-1)  # (batch, num_nodes, num_nodes)
        attn_weights = F.softmax(attn_scores, dim=-1)  # 对所有邻居归一化

        # 消息：[h_j || e_ij]
        msg_input = torch.cat([node_j_expand, edge_features], dim=-1)
        # (batch, num_nodes, num_nodes, node_dim + edge_dim)

        messages = self.W_msg(msg_input)  # (batch, num_nodes, num_nodes, out_dim)

        # 加权聚合
        aggregated_msg = torch.sum(attn_weights.unsqueeze(-1) * messages, dim=2)
        # (batch, num_nodes, out_dim)

        # 合并自环和邻居消息
        updated_nodes = self_msg + aggregated_msg
        updated_nodes = F.relu(updated_nodes)
        updated_nodes = self.dropout(updated_nodes)
        updated_nodes = self.layer_norm(updated_nodes)

        return updated_nodes


class AttentionPooling(nn.Module):
    """注意力池化层"""
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)

        Returns:
            pooled: (batch, hidden_dim)
        """
        attn_scores = self.attention(x).squeeze(-1)  # (batch, num_nodes)
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, num_nodes)

        pooled = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, hidden_dim)

        return pooled


class AF3_GNN(nn.Module):
    """
    AF3图神经网络模型

    架构:
        Node features (batch, num_nodes, 384) + Edge features (batch, num_nodes, num_nodes, 128)
        → Input projection
        → 1-2 layers of Edge-conditioned Graph Conv
        → Attention pooling
        → MLP
        → Scalar output
    """
    def __init__(self, node_dim=384, edge_dim=128, hidden_dim=256,
                 num_gnn_layers=2, dropout=0.4, mlp_dims=[128, 64]):
        super(AF3_GNN, self).__init__()

        # 输入投影
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        # GNN层
        self.gnn_layers = nn.ModuleList()
        for i in range(num_gnn_layers):
            in_dim = hidden_dim
            self.gnn_layers.append(
                EdgeConditionedGraphConv(in_dim, hidden_dim, hidden_dim, dropout)
            )

        # 注意力池化
        self.attention_pool = AttentionPooling(hidden_dim)

        # MLP输出层
        mlp_layers = []
        prev_dim = hidden_dim
        for mlp_dim in mlp_dims:
            mlp_layers.append(nn.Linear(prev_dim, mlp_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout))
            prev_dim = mlp_dim
        mlp_layers.append(nn.Linear(prev_dim, 1))

        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, node_features, edge_features):
        """
        Args:
            node_features: (batch, num_nodes, 384)
            edge_features: (batch, num_nodes, num_nodes, 128)

        Returns:
            output: (batch, 1)
        """
        # 投影
        node_features = F.relu(self.node_proj(node_features))
        edge_features = F.relu(self.edge_proj(edge_features))

        # GNN层
        for gnn_layer in self.gnn_layers:
            node_features = gnn_layer(node_features, edge_features)

        # 全局池化
        graph_repr = self.attention_pool(node_features)  # (batch, hidden_dim)

        # MLP输出
        output = self.mlp(graph_repr)  # (batch, 1)

        return output


def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("=" * 70)
    print("测试AF3 GNN模型")
    print("=" * 70)

    # 创建测试数据
    batch_size = 2
    num_nodes = 100
    node_dim = 384
    edge_dim = 128

    node_features = torch.randn(batch_size, num_nodes, node_dim)
    edge_features = torch.randn(batch_size, num_nodes, num_nodes, edge_dim)

    # 测试1层GNN
    print("\n=== 1-Layer GNN ===")
    model_1layer = AF3_GNN(
        node_dim=384,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=1,
        dropout=0.4
    )
    print(f"参数量: {count_parameters(model_1layer):,}")

    output = model_1layer(node_features, edge_features)
    print(f"输入: nodes={node_features.shape}, edges={edge_features.shape}")
    print(f"输出: {output.shape}")
    print(f"输出值: {output.squeeze()}")

    # 测试2层GNN
    print("\n=== 2-Layer GNN ===")
    model_2layer = AF3_GNN(
        node_dim=384,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.4
    )
    print(f"参数量: {count_parameters(model_2layer):,}")

    output = model_2layer(node_features, edge_features)
    print(f"输入: nodes={node_features.shape}, edges={edge_features.shape}")
    print(f"输出: {output.shape}")
    print(f"输出值: {output.squeeze()}")

    print("\n" + "=" * 70)
    print("模型测试完成！")
    print("=" * 70)
