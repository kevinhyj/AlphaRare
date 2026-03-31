#!/usr/bin/env python3
"""
Transformer版本的AF3模型

使用Transformer Encoder处理节点序列，pair embeddings作为注意力偏置
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class AttentionPooling(nn.Module):
    """注意力池化层"""
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, hidden_dim)
        Returns:
            pooled: (batch, hidden_dim)
        """
        attn_scores = self.attention(x).squeeze(-1)  # (batch, seq_len)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)
        return pooled


class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, max_len=200):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class TransformerEncoderWithEdges(nn.Module):
    """
    Transformer Encoder，使用pair embeddings作为注意力偏置

    关键创新：pair_embeddings调制self-attention
    """
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super(TransformerEncoderWithEdges, self).__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        # Multi-head attention
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Edge bias projection
        self.edge_bias_proj = nn.Linear(d_model, nhead)  # 投影到每个head

        # Feed-forward
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_features):
        """
        Args:
            x: (batch, seq_len, d_model) - 节点特征
            edge_features: (batch, seq_len, seq_len, d_model) - 边特征

        Returns:
            x: (batch, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # === Multi-Head Attention with Edge Bias ===

        # 计算Q, K, V
        Q = self.q_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim)
        K = self.k_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim)
        V = self.v_proj(x).view(batch_size, seq_len, self.nhead, self.head_dim)

        # (batch, nhead, seq_len, head_dim)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # (batch, nhead, seq_len, seq_len)

        # 使用edge features作为注意力偏置
        edge_bias = self.edge_bias_proj(edge_features)  # (batch, seq_len, seq_len, nhead)
        edge_bias = edge_bias.permute(0, 3, 1, 2)  # (batch, nhead, seq_len, seq_len)

        scores = scores + edge_bias  # 关键：pair embeddings调制注意力！

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 加权求和
        attn_output = torch.matmul(attn_weights, V)  # (batch, nhead, seq_len, head_dim)
        attn_output = attn_output.transpose(1, 2).contiguous()  # (batch, seq_len, nhead, head_dim)
        attn_output = attn_output.view(batch_size, seq_len, self.d_model)

        attn_output = self.out_proj(attn_output)

        # 残差连接
        x = self.norm1(x + self.dropout(attn_output))

        # Feed-forward
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))

        return x


class AF3_Transformer(nn.Module):
    """
    AF3 Transformer模型

    架构:
        Node features (batch, seq_len, 384) + Edge features (batch, seq_len, seq_len, 128)
        → Input projection
        → Positional encoding
        → N layers of Transformer Encoder (with edge bias)
        → Attention pooling
        → MLP
        → Scalar output
    """
    def __init__(self, node_dim=384, edge_dim=128, hidden_dim=256,
                 num_layers=2, nhead=4, dim_feedforward=512,
                 dropout=0.4, mlp_dims=[128, 64]):
        super(AF3_Transformer, self).__init__()

        # 输入投影
        self.node_proj = nn.Linear(node_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        # 位置编码
        self.pos_encoder = PositionalEncoding(hidden_dim)

        # Transformer Encoder layers
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderWithEdges(
                d_model=hidden_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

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
            node_features: (batch, seq_len, 384)
            edge_features: (batch, seq_len, seq_len, 128)

        Returns:
            output: (batch, 1)
        """
        # 投影
        node_features = F.relu(self.node_proj(node_features))
        edge_features = F.relu(self.edge_proj(edge_features))

        # 位置编码
        node_features = self.pos_encoder(node_features)

        # Transformer layers
        for layer in self.transformer_layers:
            node_features = layer(node_features, edge_features)

        # 全局池化
        graph_repr = self.attention_pool(node_features)

        # MLP输出
        output = self.mlp(graph_repr)

        return output


class AF3_TransformerSimple(nn.Module):
    """
    简化版Transformer（不使用edge bias，只用标准Transformer）

    用于对比：有edge bias vs 无edge bias
    """
    def __init__(self, node_dim=384, edge_dim=128, hidden_dim=256,
                 num_layers=2, nhead=4, dim_feedforward=512,
                 dropout=0.4, mlp_dims=[128, 64]):
        super(AF3_TransformerSimple, self).__init__()

        # 输入投影（edge不使用）
        self.node_proj = nn.Linear(node_dim, hidden_dim)

        # 位置编码
        self.pos_encoder = PositionalEncoding(hidden_dim)

        # 标准Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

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
            node_features: (batch, seq_len, 384)
            edge_features: (batch, seq_len, seq_len, 128) - 不使用

        Returns:
            output: (batch, 1)
        """
        # 投影
        node_features = F.relu(self.node_proj(node_features))

        # 位置编码
        node_features = self.pos_encoder(node_features)

        # Transformer
        node_features = self.transformer(node_features)

        # 全局池化
        graph_repr = self.attention_pool(node_features)

        # MLP输出
        output = self.mlp(graph_repr)

        return output


def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("=" * 70)
    print("测试AF3 Transformer模型")
    print("=" * 70)

    # 创建测试数据
    batch_size = 2
    seq_len = 100
    node_dim = 384
    edge_dim = 128

    node_features = torch.randn(batch_size, seq_len, node_dim)
    edge_features = torch.randn(batch_size, seq_len, seq_len, edge_dim)

    # 测试Transformer with Edge Bias
    print("\n=== Transformer with Edge Bias (2 layers) ===")
    model_edge = AF3_Transformer(
        node_dim=384,
        edge_dim=128,
        hidden_dim=256,
        num_layers=2,
        nhead=4,
        dropout=0.4
    )
    print(f"参数量: {count_parameters(model_edge):,}")

    output = model_edge(node_features, edge_features)
    print(f"输入: nodes={node_features.shape}, edges={edge_features.shape}")
    print(f"输出: {output.shape}")
    print(f"输出值: {output.squeeze()}")

    # 测试Simple Transformer (无edge bias)
    print("\n=== Simple Transformer (2 layers, no edge bias) ===")
    model_simple = AF3_TransformerSimple(
        node_dim=384,
        edge_dim=128,
        hidden_dim=256,
        num_layers=2,
        nhead=4,
        dropout=0.4
    )
    print(f"参数量: {count_parameters(model_simple):,}")

    output = model_simple(node_features, edge_features)
    print(f"输入: nodes={node_features.shape}, edges={edge_features.shape}")
    print(f"输出: {output.shape}")
    print(f"输出值: {output.squeeze()}")

    print("\n" + "=" * 70)
    print("模型测试完成！")
    print("=" * 70)
