#!/usr/bin/env python3
"""
多种图池化/降维方法

保持Edge-conditioned GNN不变，只改变池化策略
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ========== 从gnn_models.py导入EdgeConditionedGraphConv ==========
class EdgeConditionedGraphConv(nn.Module):
    """带边特征的图卷积层（复制自gnn_models.py）"""
    def __init__(self, node_dim, edge_dim, out_dim, dropout=0.3):
        super(EdgeConditionedGraphConv, self).__init__()
        self.W_self = nn.Linear(node_dim, out_dim)
        self.W_msg = nn.Linear(node_dim + edge_dim, out_dim)
        self.attention = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(self, node_features, edge_features):
        batch_size, num_nodes, node_dim = node_features.shape
        self_msg = self.W_self(node_features)

        node_i = node_features.unsqueeze(2)
        node_j = node_features.unsqueeze(1)
        node_i_expand = node_i.expand(-1, -1, num_nodes, -1)
        node_j_expand = node_j.expand(-1, num_nodes, -1, -1)

        attn_input = torch.cat([node_i_expand, node_j_expand, edge_features], dim=-1)
        attn_scores = self.attention(attn_input).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=-1)

        msg_input = torch.cat([node_j_expand, edge_features], dim=-1)
        messages = self.W_msg(msg_input)
        aggregated_msg = torch.sum(attn_weights.unsqueeze(-1) * messages, dim=2)

        updated_nodes = self_msg + aggregated_msg
        updated_nodes = F.relu(updated_nodes)
        updated_nodes = self.dropout(updated_nodes)
        updated_nodes = self.layer_norm(updated_nodes)

        return updated_nodes


# ========== 池化方法 ==========

class GlobalMeanPooling(nn.Module):
    """全局平均池化"""
    def __init__(self, hidden_dim):
        super(GlobalMeanPooling, self).__init__()

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        return torch.mean(x, dim=1)


class GlobalMaxPooling(nn.Module):
    """全局最大池化"""
    def __init__(self, hidden_dim):
        super(GlobalMaxPooling, self).__init__()

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        return torch.max(x, dim=1)[0]


class GlobalSumPooling(nn.Module):
    """全局求和池化"""
    def __init__(self, hidden_dim):
        super(GlobalSumPooling, self).__init__()

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        return torch.sum(x, dim=1)


class AttentionPooling(nn.Module):
    """单头注意力池化（当前使用的）"""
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
        attn_scores = self.attention(x).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)
        return pooled


class MultiHeadAttentionPooling(nn.Module):
    """多头注意力池化"""
    def __init__(self, hidden_dim, num_heads=4):
        super(MultiHeadAttentionPooling, self).__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        # 每个head一个注意力投影
        self.attention_heads = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(num_heads)
        ])

        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        batch_size, num_nodes, hidden_dim = x.shape

        # 分割成多个head
        x_heads = x.view(batch_size, num_nodes, self.num_heads, self.head_dim)
        # (batch, num_heads, num_nodes, head_dim)
        x_heads = x_heads.transpose(1, 2)

        pooled_heads = []
        for i, attn_layer in enumerate(self.attention_heads):
            # 对第i个head计算注意力
            head_x = x_heads[:, i, :, :]  # (batch, num_nodes, head_dim)

            # 投影回全维度计算注意力
            head_x_full = x  # 使用完整特征
            attn_scores = attn_layer(head_x_full).squeeze(-1)  # (batch, num_nodes)
            attn_weights = F.softmax(attn_scores, dim=1)

            # 池化这个head
            pooled_head = torch.bmm(attn_weights.unsqueeze(1), head_x.unsqueeze(1).expand(-1, num_nodes, -1))
            pooled_head = pooled_head.squeeze(1)  # (batch, head_dim)
            pooled_heads.append(pooled_head)

        # 拼接所有head
        pooled = torch.cat(pooled_heads, dim=-1)  # (batch, hidden_dim)
        pooled = self.output_proj(pooled)

        return pooled


class GatedAttentionPooling(nn.Module):
    """门控注意力池化"""
    def __init__(self, hidden_dim):
        super(GatedAttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        # 计算门控
        gates = self.gate(x)  # (batch, num_nodes, hidden_dim)

        # 门控调制特征
        gated_x = x * gates

        # 注意力池化
        attn_scores = self.attention(gated_x).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled = torch.bmm(attn_weights.unsqueeze(1), gated_x).squeeze(1)

        return pooled


class Set2SetPooling(nn.Module):
    """Set2Set池化（基于LSTM）"""
    def __init__(self, hidden_dim, num_steps=3):
        super(Set2SetPooling, self).__init__()
        self.num_steps = num_steps
        self.hidden_dim = hidden_dim

        # LSTM
        self.lstm = nn.LSTM(hidden_dim * 2, hidden_dim, batch_first=True)

        # 注意力
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim * 2)
        """
        batch_size, num_nodes, hidden_dim = x.shape

        # 初始化LSTM隐藏状态
        h = torch.zeros(1, batch_size, hidden_dim, device=x.device)
        c = torch.zeros(1, batch_size, hidden_dim, device=x.device)

        q_star = torch.zeros(batch_size, hidden_dim * 2, device=x.device)

        for _ in range(self.num_steps):
            # LSTM读取
            q, (h, c) = self.lstm(q_star.unsqueeze(1), (h, c))
            q = q.squeeze(1)  # (batch, hidden_dim)

            # 注意力
            attn_scores = torch.bmm(x, q.unsqueeze(-1)).squeeze(-1)  # (batch, num_nodes)
            attn_weights = F.softmax(attn_scores, dim=1)

            # 读取
            r = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, hidden_dim)

            # 更新q_star
            q_star = torch.cat([q, r], dim=-1)

        return q_star


class MeanMaxPooling(nn.Module):
    """Mean + Max拼接池化"""
    def __init__(self, hidden_dim):
        super(MeanMaxPooling, self).__init__()
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        mean_pool = torch.mean(x, dim=1)
        max_pool = torch.max(x, dim=1)[0]

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        pooled = self.proj(pooled)

        return pooled


class SortPooling(nn.Module):
    """排序池化（取top-k节点）"""
    def __init__(self, hidden_dim, k=10):
        super(SortPooling, self).__init__()
        self.k = k
        self.conv1d = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        """
        Args:
            x: (batch, num_nodes, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        batch_size, num_nodes, hidden_dim = x.shape

        # 按最后一维排序（可以改成按模长）
        sorted_x, _ = torch.sort(x, dim=1, descending=True)

        # 取top-k
        k = min(self.k, num_nodes)
        top_k = sorted_x[:, :k, :]  # (batch, k, hidden_dim)

        # 1D卷积
        top_k = top_k.transpose(1, 2)  # (batch, hidden_dim, k)
        conv_out = F.relu(self.conv1d(top_k))

        # 池化
        pooled = self.pool(conv_out).squeeze(-1)  # (batch, hidden_dim)

        return pooled


# ========== 通用GNN模型（可切换池化方法） ==========

class AF3_GNN_FlexiblePooling(nn.Module):
    """
    AF3 GNN with flexible pooling

    可以选择不同的池化方法
    """
    def __init__(self, node_dim=384, edge_dim=128, hidden_dim=256,
                 num_gnn_layers=2, dropout=0.4, mlp_dims=[128, 64],
                 pooling_type='attention'):
        super(AF3_GNN_FlexiblePooling, self).__init__()

        # 输入投影
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        # GNN层
        self.gnn_layers = nn.ModuleList()
        for i in range(num_gnn_layers):
            self.gnn_layers.append(
                EdgeConditionedGraphConv(hidden_dim, hidden_dim, hidden_dim, dropout)
            )

        # 池化层（根据类型选择）
        if pooling_type == 'mean':
            self.pooling = GlobalMeanPooling(hidden_dim)
            pool_output_dim = hidden_dim
        elif pooling_type == 'max':
            self.pooling = GlobalMaxPooling(hidden_dim)
            pool_output_dim = hidden_dim
        elif pooling_type == 'sum':
            self.pooling = GlobalSumPooling(hidden_dim)
            pool_output_dim = hidden_dim
        elif pooling_type == 'attention':
            self.pooling = AttentionPooling(hidden_dim)
            pool_output_dim = hidden_dim
        elif pooling_type == 'multihead_attention':
            self.pooling = MultiHeadAttentionPooling(hidden_dim, num_heads=4)
            pool_output_dim = hidden_dim
        elif pooling_type == 'gated_attention':
            self.pooling = GatedAttentionPooling(hidden_dim)
            pool_output_dim = hidden_dim
        elif pooling_type == 'set2set':
            self.pooling = Set2SetPooling(hidden_dim, num_steps=3)
            pool_output_dim = hidden_dim * 2
        elif pooling_type == 'mean_max':
            self.pooling = MeanMaxPooling(hidden_dim)
            pool_output_dim = hidden_dim
        elif pooling_type == 'sort':
            self.pooling = SortPooling(hidden_dim, k=10)
            pool_output_dim = hidden_dim
        else:
            raise ValueError(f"Unknown pooling type: {pooling_type}")

        # MLP输出层
        mlp_layers = []
        prev_dim = pool_output_dim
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

        # 池化
        graph_repr = self.pooling(node_features)

        # MLP输出
        output = self.mlp(graph_repr)

        return output


def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("=" * 70)
    print("测试不同池化方法")
    print("=" * 70)

    # 创建测试数据
    batch_size = 2
    num_nodes = 100
    node_dim = 384
    edge_dim = 128

    node_features = torch.randn(batch_size, num_nodes, node_dim)
    edge_features = torch.randn(batch_size, num_nodes, num_nodes, edge_dim)

    pooling_types = [
        'mean', 'max', 'sum', 'attention',
        'multihead_attention', 'gated_attention',
        'set2set', 'mean_max', 'sort'
    ]

    for pool_type in pooling_types:
        print(f"\n=== Pooling: {pool_type} ===")

        model = AF3_GNN_FlexiblePooling(
            node_dim=384,
            edge_dim=128,
            hidden_dim=256,
            num_gnn_layers=2,
            dropout=0.4,
            pooling_type=pool_type
        )

        print(f"参数量: {count_parameters(model):,}")

        output = model(node_features, edge_features)
        print(f"输出: {output.shape}")
        print(f"输出值: {output.squeeze()}")

    print("\n" + "=" * 70)
    print("测试完成！")
    print("=" * 70)
