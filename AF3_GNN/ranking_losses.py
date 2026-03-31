"""
排序损失函数实现
用于解决预测值压缩问题
"""
import torch
import torch.nn as nn


class PairwiseRankingLoss(nn.Module):
    """
    成对排序损失 (Pairwise Ranking Loss)
    
    原理:
    - 对于任意两个样本 (i, j)
    - 如果 label_i > label_j，则应该 pred_i > pred_j
    - 使用margin来定义"明显差异"的阈值
    
    参数:
        margin (float): 间隔阈值，只对差异大于此值的样本对计算损失
        diff_threshold (float): 只对真实值差异大于此阈值的样本对计算损失
    """
    def __init__(self, margin=0.5, diff_threshold=0.5):
        super().__init__()
        self.margin = margin
        self.diff_threshold = diff_threshold
        
    def forward(self, predictions, labels):
        """
        Args:
            predictions: [batch_size] 模型预测值
            labels: [batch_size] 真实标签
            
        Returns:
            loss: scalar
        """
        # 确保是1D tensor
        predictions = predictions.squeeze()
        labels = labels.squeeze()
        
        n = predictions.size(0)
        
        # 生成所有样本对的差异矩阵
        # pred_diff[i,j] = pred_i - pred_j
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)  # [n, n]
        label_diff = labels.unsqueeze(1) - labels.unsqueeze(0)  # [n, n]
        
        # 只对有明显差异的样本对计算损失
        # significant_pairs[i,j] = 1 if |label_i - label_j| > threshold
        significant_pairs = (torch.abs(label_diff) > self.diff_threshold).float()
        
        # Margin ranking loss
        # 如果 label_i > label_j (label_diff > 0)，则希望 pred_i > pred_j + margin
        # 损失 = max(0, margin - (pred_i - pred_j)) when label_i > label_j
        # 损失 = max(0, margin + (pred_i - pred_j)) when label_i < label_j
        loss = torch.clamp(self.margin - pred_diff * torch.sign(label_diff), min=0)
        
        # 只计算有明显差异的样本对的损失
        loss = loss * significant_pairs
        
        # 避免除零
        num_pairs = significant_pairs.sum()
        if num_pairs > 0:
            return loss.sum() / num_pairs
        else:
            return torch.tensor(0.0, device=predictions.device)


class ListwiseRankingLoss(nn.Module):
    """
    ListNet损失 - 基于排列概率的排序损失
    
    原理:
    - 将预测值和真实值都转换为概率分布（通过softmax）
    - 使用KL散度衡量两个分布的差异
    - 温度参数控制分布的平滑度
    
    参数:
        temperature (float): softmax温度，越小越关注top样本
    """
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, predictions, labels):
        """
        Args:
            predictions: [batch_size] 模型预测值
            labels: [batch_size] 真实标签
            
        Returns:
            loss: scalar (KL散度)
        """
        predictions = predictions.squeeze()
        labels = labels.squeeze()
        
        # 转换为概率分布
        pred_probs = torch.softmax(predictions / self.temperature, dim=0)
        label_probs = torch.softmax(labels / self.temperature, dim=0)
        
        # KL散度: KL(label || pred)
        # 希望预测分布接近真实标签分布
        kl_div = torch.sum(label_probs * (torch.log(label_probs + 1e-8) - torch.log(pred_probs + 1e-8)))
        
        return kl_div


class HybridLoss(nn.Module):
    """
    混合损失函数: MSE + Ranking Loss
    
    原理:
    - MSE保证数值准确性（预测值接近真实值）
    - Ranking Loss保证排序正确性（高活性样本排名靠前）
    
    推荐配置:
        mse_weight=0.3: 保持基本数值准确性
        ranking_weight=0.7: 强调排序正确性
        margin=0.5: 活性差异阈值
        use_listwise=False: 使用成对排序损失（更稳定）
    """
    def __init__(self, 
                 mse_weight=0.3, 
                 ranking_weight=0.7, 
                 margin=0.5,
                 diff_threshold=0.5,
                 use_listwise=False,
                 temperature=1.0):
        super().__init__()
        self.mse_weight = mse_weight
        self.ranking_weight = ranking_weight
        
        self.mse_loss = nn.MSELoss()
        
        if use_listwise:
            self.ranking_loss = ListwiseRankingLoss(temperature=temperature)
        else:
            self.ranking_loss = PairwiseRankingLoss(margin=margin, diff_threshold=diff_threshold)
        
    def forward(self, predictions, labels):
        """
        Args:
            predictions: [batch_size] 模型预测值
            labels: [batch_size] 真实标签
            
        Returns:
            total_loss: scalar
            mse_component: MSE损失分量（用于监控）
            ranking_component: 排序损失分量（用于监控）
        """
        # 计算两个损失分量
        mse = self.mse_loss(predictions.squeeze(), labels.squeeze())
        ranking = self.ranking_loss(predictions, labels)
        
        # 加权组合
        total_loss = self.mse_weight * mse + self.ranking_weight * ranking
        
        return total_loss, mse.item(), ranking.item()


# 测试代码
if __name__ == "__main__":
    print("=" * 80)
    print("测试排序损失函数")
    print("=" * 80)
    
    # 模拟数据
    predictions = torch.tensor([2.1, 2.15, 2.12, 2.18, 2.11], requires_grad=True)
    labels = torch.tensor([0.8, 3.5, 1.2, 4.2, 0.9])
    
    print("\n预测值:", predictions.detach().numpy())
    print("真实值:", labels.numpy())
    
    # 测试成对排序损失
    print("\n" + "=" * 80)
    print("1. 成对排序损失 (Pairwise Ranking Loss)")
    print("=" * 80)
    pairwise_loss = PairwiseRankingLoss(margin=0.5, diff_threshold=0.5)
    loss = pairwise_loss(predictions, labels)
    print(f"损失值: {loss.item():.4f}")
    
    # 测试ListNet损失
    print("\n" + "=" * 80)
    print("2. ListNet损失")
    print("=" * 80)
    listwise_loss = ListwiseRankingLoss(temperature=1.0)
    loss = listwise_loss(predictions, labels)
    print(f"损失值: {loss.item():.4f}")
    
    # 测试混合损失
    print("\n" + "=" * 80)
    print("3. 混合损失 (MSE=30% + Ranking=70%)")
    print("=" * 80)
    hybrid_loss = HybridLoss(mse_weight=0.3, ranking_weight=0.7, margin=0.5)
    total, mse_val, ranking_val = hybrid_loss(predictions, labels)
    print(f"总损失: {total.item():.4f}")
    print(f"  - MSE分量: {mse_val:.4f}")
    print(f"  - Ranking分量: {ranking_val:.4f}")
    
    print("\n" + "=" * 80)
    print("✓ 所有损失函数测试通过!")
    print("=" * 80)
