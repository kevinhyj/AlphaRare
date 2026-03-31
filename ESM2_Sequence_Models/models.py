#!/usr/bin/env python3
"""
序列模型定义：BiGRU和TCN，都使用注意力池化
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """
    可学习的注意力池化层

    输入: (batch, seq_len, hidden_dim)
    输出: (batch, hidden_dim)
    """
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x, mask=None):
        """
        Args:
            x: (batch, seq_len, hidden_dim)
            mask: (batch, seq_len) - 1表示有效位置，0表示padding

        Returns:
            pooled: (batch, hidden_dim)
        """
        # 计算注意力分数
        attn_scores = self.attention(x)  # (batch, seq_len, 1)
        attn_scores = attn_scores.squeeze(-1)  # (batch, seq_len)

        # 对padding位置进行mask
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        # Softmax归一化
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, seq_len)

        # 加权求和
        pooled = torch.bmm(attn_weights.unsqueeze(1), x)  # (batch, 1, hidden_dim)
        pooled = pooled.squeeze(1)  # (batch, hidden_dim)

        return pooled


class BiGRUModel(nn.Module):
    """
    BiGRU + 注意力池化模型

    架构:
        Input (batch, seq_len, 1280)
        → Linear projection (1280 → hidden_dim)
        → BiGRU
        → Attention pooling
        → MLP
        → Scalar output
    """
    def __init__(self, input_dim=1280, hidden_dim=128, num_layers=1,
                 dropout=0.4, mlp_dims=[64]):
        super(BiGRUModel, self).__init__()

        # 输入投影
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.proj_dropout = nn.Dropout(dropout)

        # BiGRU
        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # 注意力池化（输入是BiGRU的双向输出，所以维度是2*hidden_dim）
        self.attention = AttentionPooling(2 * hidden_dim)

        # MLP输出层
        mlp_layers = []
        prev_dim = 2 * hidden_dim
        for mlp_dim in mlp_dims:
            mlp_layers.append(nn.Linear(prev_dim, mlp_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout))
            prev_dim = mlp_dim
        mlp_layers.append(nn.Linear(prev_dim, 1))

        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x, lengths):
        """
        Args:
            x: (batch, seq_len, 1280) - 序列级embeddings
            lengths: (batch,) - 每个序列的真实长度

        Returns:
            output: (batch, 1) - 预测值
        """
        batch_size, seq_len, _ = x.shape

        # 输入投影
        x = self.input_proj(x)  # (batch, seq_len, hidden_dim)
        x = F.relu(x)
        x = self.proj_dropout(x)

        # BiGRU
        # 使用pack_padded_sequence加速
        packed_x = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.bigru(packed_x)
        x, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len
        )
        # x: (batch, seq_len, 2*hidden_dim)

        # 创建mask
        mask = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len) < lengths.unsqueeze(1)

        # 注意力池化
        x = self.attention(x, mask)  # (batch, 2*hidden_dim)

        # MLP输出
        output = self.mlp(x)  # (batch, 1)

        return output


class TemporalBlock(nn.Module):
    """
    TCN的基本块：因果卷积 + 残差连接
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation,
                 padding, dropout=0.2):
        super(TemporalBlock, self).__init__()

        # 第一个卷积
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # 第二个卷积
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # 残差连接（如果输入输出维度不同，需要1x1卷积）
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Args:
            x: (batch, channels, seq_len)
        """
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        # 残差连接
        res = x if self.downsample is None else self.downsample(x)

        # 处理长度不匹配（由于padding）
        if res.size(2) != out.size(2):
            # 裁剪到相同长度
            diff = res.size(2) - out.size(2)
            res = res[:, :, diff//2:res.size(2)-diff//2] if diff > 0 else res
            out = out[:, :, -res.size(2):] if out.size(2) > res.size(2) else out

        return self.relu(out + res)


class TCNModel(nn.Module):
    """
    Temporal Convolutional Network + 注意力池化模型

    架构:
        Input (batch, seq_len, 1280)
        → Linear projection (1280 → hidden_dim)
        → TCN (多个TemporalBlock，膨胀卷积)
        → Attention pooling
        → MLP
        → Scalar output
    """
    def __init__(self, input_dim=1280, hidden_dim=128, num_channels=[128, 128],
                 kernel_size=3, dropout=0.4, mlp_dims=[64]):
        super(TCNModel, self).__init__()

        # 输入投影
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.proj_dropout = nn.Dropout(dropout)

        # TCN layers
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_channels = hidden_dim if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]

            # 计算padding以保持序列长度
            padding = (kernel_size - 1) * dilation // 2

            layers.append(TemporalBlock(
                in_channels, out_channels, kernel_size,
                stride=1, dilation=dilation, padding=padding, dropout=dropout
            ))

        self.tcn = nn.Sequential(*layers)

        # 注意力池化
        self.attention = AttentionPooling(num_channels[-1])

        # MLP输出层
        mlp_layers = []
        prev_dim = num_channels[-1]
        for mlp_dim in mlp_dims:
            mlp_layers.append(nn.Linear(prev_dim, mlp_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout))
            prev_dim = mlp_dim
        mlp_layers.append(nn.Linear(prev_dim, 1))

        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x, lengths):
        """
        Args:
            x: (batch, seq_len, 1280) - 序列级embeddings
            lengths: (batch,) - 每个序列的真实长度

        Returns:
            output: (batch, 1) - 预测值
        """
        batch_size, seq_len, _ = x.shape

        # 输入投影
        x = self.input_proj(x)  # (batch, seq_len, hidden_dim)
        x = F.relu(x)
        x = self.proj_dropout(x)

        # TCN需要 (batch, channels, seq_len) 格式
        x = x.transpose(1, 2)  # (batch, hidden_dim, seq_len)

        # TCN
        x = self.tcn(x)  # (batch, hidden_dim, seq_len)

        # 转回 (batch, seq_len, channels)
        x = x.transpose(1, 2)  # (batch, seq_len, hidden_dim)

        # 创建mask
        mask = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len) < lengths.unsqueeze(1)

        # 注意力池化
        x = self.attention(x, mask)  # (batch, hidden_dim)

        # MLP输出
        output = self.mlp(x)  # (batch, 1)

        return output


def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 测试模型
    print("=" * 70)
    print("测试序列模型")
    print("=" * 70)

    # 创建测试数据
    batch_size = 4
    seq_len = 100
    input_dim = 1280

    x = torch.randn(batch_size, seq_len, input_dim)
    lengths = torch.tensor([80, 90, 95, 100])

    # 测试BiGRU
    print("\n=== BiGRU Model ===")
    bigru_model = BiGRUModel(
        input_dim=input_dim,
        hidden_dim=128,
        num_layers=1,
        dropout=0.4
    )
    print(f"参数量: {count_parameters(bigru_model):,}")

    output = bigru_model(x, lengths)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"输出值: {output.squeeze()}")

    # 测试TCN
    print("\n=== TCN Model ===")
    tcn_model = TCNModel(
        input_dim=input_dim,
        hidden_dim=128,
        num_channels=[128, 128],
        kernel_size=3,
        dropout=0.4
    )
    print(f"参数量: {count_parameters(tcn_model):,}")

    output = tcn_model(x, lengths)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"输出值: {output.squeeze()}")

    print("\n" + "=" * 70)
    print("模型测试完成！")
    print("=" * 70)
