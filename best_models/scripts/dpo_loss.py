"""
Plackett-Luce Ranking Loss (ListMLE)
用于 DPO 微调，优化预测分数的相对排序

路径说明:
    - 本脚本位于 best_models/scripts/
    - 导入 models/ 中的模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
from pathlib import Path

# 添加模型目录到路径 (af3_single_only 模型目录)
MODEL_DIR = Path(__file__).parent.parent / 'af3_single_only_with_receptor_seed456'
sys.path.insert(0, str(MODEL_DIR))


class PlackettLuceLoss(nn.Module):
    """
    Plackett-Luce Ranking Loss (ListMLE)

    核心思想：模型预测的分数排序应该与真实标签的排序一致

    数学公式:
        Loss = - Σ_i [ score_i - log( Σ_{j=i}^N exp(score_j) ) ]

    其中 N 是列表长度，score_i 是排序后第 i 位的预测分数
    """
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred: (batch_size, 1) or (batch_size,) - 模型预测的 Fitness Score
            y_true: (batch_size, 1) or (batch_size,) - 真实的 Activity/Fitness

        注意：这里的 batch_size 就是列表长度 (List Size)
        """
        # 展平
        y_pred = y_pred.view(-1)
        y_true = y_true.view(-1)

        # 1. 根据真实标签 y_true 从大到小排序 (降序)
        true_sorted_indices = torch.argsort(y_true, dim=0, descending=True)
        pred_sorted = y_pred[true_sorted_indices]

        # 2. 应用温度系数 (温度越低，分布越尖锐，梯度越强)
        pred_sorted = pred_sorted / self.temperature

        # 3. 计算 Plackett-Luce Log-Likelihood
        # 使用 logcumsumexp 技巧进行数值稳定的高效计算

        # Flip trick: logcumsumexp works from left to right, strictly we need sum from i to N.
        pred_sorted_rev = torch.flip(pred_sorted, dims=[0])
        log_cumsum_exp_rev = torch.logcumsumexp(pred_sorted_rev, dim=0)
        log_cumsum_exp = torch.flip(log_cumsum_exp_rev, dims=[0])

        # Log Likelihood = score - log_sum_exp
        log_likelihood = pred_sorted - log_cumsum_exp

        # Loss is negative log likelihood
        loss = -torch.mean(log_likelihood)

        return loss


class PairwiseRankingLoss(nn.Module):
    """
    Pairwise Ranking Loss (对比学习风格)

    对于列表中的每一对样本，如果顺序正确则不惩罚，顺序错误则惩罚
    更适合极小样本场景
    """
    def __init__(self, margin=0.0):
        super().__init__()
        self.margin = margin

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred: (batch_size,) - 模型预测分数
            y_true: (batch_size,) - 真实活性
        """
        y_pred = y_pred.view(-1)
        y_true = y_true.view(-1)

        n = len(y_pred)
        loss = 0.0
        count = 0

        # 遍历所有正样本对
        for i in range(n):
            for j in range(i+1, n):
                # 如果 y_true[i] > y_true[j]，则 y_pred[i] 应该 > y_pred[j]
                if y_true[i] > y_true[j]:
                    # hinge loss: max(0, margin + pred_j - pred_i)
                    pair_loss = torch.relu(self.margin + y_pred[j] - y_pred[i])
                    loss += pair_loss
                    count += 1

        if count > 0:
            loss = loss / count

        return loss


if __name__ == "__main__":
    # 简单测试
    loss_fn = PlackettLuceLoss(temperature=0.1)

    # 测试用例: 完美排序 (应该损失为0)
    y_pred = torch.tensor([3.0, 2.0, 1.0])
    y_true = torch.tensor([3.0, 2.0, 1.0])
    l = loss_fn(y_pred, y_true)
    print(f"完美排序 loss: {l.item():.4f}")

    # 测试用例: 错误排序
    y_pred = torch.tensor([1.0, 2.0, 3.0])  # 预测反了
    y_true = torch.tensor([3.0, 2.0, 1.0])
    l = loss_fn(y_pred, y_true)
    print(f"错误排序 loss: {l.item():.4f}")
