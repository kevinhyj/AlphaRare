# 预测值压缩问题分析与解决方案

## 问题诊断

### 当前状态
- **预测值范围**: [2.1036, 2.1378] (仅0.034)
- **真实值范围**: [0.6995, 4.6950] (4.0)
- **压缩率**: 99.15% (输出几乎完全坍缩到均值附近)

### 根本原因
1. **MSE Loss的局限性**: 
   - MSE对离群值惩罚过重 (平方项)
   - 模型倾向于预测均值以最小化总体损失
   - 在小样本(36个)情况下更明显

2. **数据分布不平衡**:
   - 高活性样本仅7个 (19%)
   - 低活性样本25个 (69%)
   - 模型偏向预测中等值

3. **排名任务与回归任务的矛盾**:
   - 我们真正关心的是**排序正确性** (Spearman相关)
   - 但训练目标是**数值接近度** (MSE)

## 解决方案

### 方案1: 改用排序损失 (Ranking Loss) ⭐ 推荐

**原理**: 直接优化排序正确性而非数值接近度

```python
import torch
import torch.nn as nn

class PairwiseRankingLoss(nn.Module):
    """成对排序损失 - 优化排序一致性"""
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin
        
    def forward(self, predictions, labels):
        # 生成所有样本对
        n = predictions.size(0)
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)  # [n, n]
        label_diff = labels.unsqueeze(1) - labels.unsqueeze(0)  # [n, n]
        
        # 计算排序是否一致
        # 如果label_i > label_j, 则应该pred_i > pred_j
        should_rank_higher = (label_diff > 0).float()
        
        # Margin ranking loss
        loss = torch.clamp(self.margin - pred_diff * torch.sign(label_diff), min=0)
        
        # 只对有明显差异的样本对计算损失 (差异>阈值)
        significant_pairs = (torch.abs(label_diff) > 0.5).float()
        loss = loss * significant_pairs
        
        return loss.sum() / (significant_pairs.sum() + 1e-8)

class ListwiseRankingLoss(nn.Module):
    """ListNet损失 - 基于排列概率"""
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, predictions, labels):
        # Top-k概率分布
        pred_probs = torch.softmax(predictions / self.temperature, dim=0)
        label_probs = torch.softmax(labels / self.temperature, dim=0)
        
        # KL散度
        loss = -torch.sum(label_probs * torch.log(pred_probs + 1e-8))
        return loss
```

**优点**:
- ✅ 直接优化排序目标
- ✅ 对离群值不敏感
- ✅ 更符合药物筛选场景

**缺点**:
- ⚠️ 计算复杂度 O(n²)
- ⚠️ 需要调整超参数 (margin, temperature)

---

### 方案2: 混合损失函数 (Hybrid Loss) ⭐⭐ 最推荐

**原理**: 结合MSE保证数值准确性 + 排序损失保证排序正确性

```python
class HybridLoss(nn.Module):
    """混合损失: MSE + Ranking"""
    def __init__(self, mse_weight=0.3, ranking_weight=0.7, margin=0.5):
        super().__init__()
        self.mse_weight = mse_weight
        self.ranking_weight = ranking_weight
        self.mse_loss = nn.MSELoss()
        self.ranking_loss = PairwiseRankingLoss(margin=margin)
        
    def forward(self, predictions, labels):
        mse = self.mse_loss(predictions, labels)
        ranking = self.ranking_loss(predictions, labels)
        return self.mse_weight * mse + self.ranking_weight * ranking
```

**推荐配置**:
- `mse_weight=0.3`: 保持基本数值准确性
- `ranking_weight=0.7`: 强调排序正确性
- `margin=0.5`: 活性差异阈值

---

### 方案3: 改用Huber Loss / SmoothL1Loss

**原理**: 对离群值使用L1惩罚而非L2，减少对极值的过度敏感

```python
criterion = nn.SmoothL1Loss(beta=1.0)
# 或
criterion = nn.HuberLoss(delta=1.0)
```

**优点**:
- ✅ 实现简单，一行代码
- ✅ 对离群值更鲁棒
- ✅ 保留回归性质

**缺点**:
- ⚠️ 仍然是回归损失，不直接优化排序

---

### 方案4: 增加输出层约束

**原理**: 添加辅助任务强制模型输出更大范围

```python
class OptimizedGNN_WithRangeConstraint(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # ... 原有结构 ...
        
        # 添加分位数预测头
        self.quantile_head = nn.Linear(hidden_dim, 3)  # 预测低/中/高三个分位数
        
    def forward(self, ...):
        # ... 原有forward ...
        
        main_pred = self.predictor(graph_emb)
        quantile_pred = self.quantile_head(graph_emb)
        
        return main_pred, quantile_pred

class RangeAwareLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        
    def forward(self, main_pred, quantile_pred, labels):
        # 主损失
        main_loss = self.mse(main_pred, labels)
        
        # 分位数损失 - 强制输出覆盖真实值范围
        q_low, q_mid, q_high = quantile_pred[:, 0], quantile_pred[:, 1], quantile_pred[:, 2]
        quantile_loss = (
            self.mse(q_low, labels.quantile(0.25)) +
            self.mse(q_mid, labels.median()) +
            self.mse(q_high, labels.quantile(0.75))
        )
        
        return main_loss + 0.5 * quantile_loss
```

---

### 方案5: 数据增强 - 重采样高活性样本

**原理**: 平衡数据分布，让模型更重视高活性样本

```python
from torch.utils.data import WeightedRandomSampler

def create_balanced_sampler(labels, threshold=2.5):
    """为高活性样本赋予更高采样权重"""
    weights = torch.ones(len(labels))
    high_activity_mask = labels > threshold
    weights[high_activity_mask] = 3.0  # 高活性样本采样权重3倍
    
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True
    )
    return sampler

# 使用
train_loader = DataLoader(
    train_dataset, 
    batch_size=8,
    sampler=create_balanced_sampler(train_labels)
)
```

---

## 推荐实施方案

### 🎯 最佳组合策略

**阶段1: 快速验证 (1小时)**
```python
# 方案3: 改用SmoothL1Loss
criterion = nn.SmoothL1Loss(beta=0.5)
```
- 最简单，立即可测试
- 预期改善: 输出范围扩大到0.5-1.0

**阶段2: 中等改进 (半天)**
```python
# 方案2: 混合损失
criterion = HybridLoss(
    mse_weight=0.3,
    ranking_weight=0.7,
    margin=0.5
)
```
- 平衡数值准确性和排序正确性
- 预期改善: 输出范围1.0-3.5, Spearman相关提升

**阶段3: 全面优化 (1-2天)**
```python
# 方案2 + 方案5
criterion = HybridLoss(mse_weight=0.3, ranking_weight=0.7)
sampler = create_balanced_sampler(train_labels, threshold=2.5)
train_loader = DataLoader(train_dataset, batch_size=8, sampler=sampler)
```
- 最全面的改进
- 预期改善: 输出范围接近真实范围，排序准确性最高

---

## 实验建议

### 评估指标
1. **输出范围**: `max(pred) - min(pred)` 应该 >1.0
2. **Spearman相关**: 主要评价指标
3. **Top-K准确率**: 预测Top10中有多少真正的高活性样本

### 超参数调优
- `ranking_weight`: [0.5, 0.6, 0.7, 0.8]
- `margin`: [0.3, 0.5, 1.0]
- `high_activity_weight`: [2.0, 3.0, 5.0]

### 验证方法
- 5-fold交叉验证
- 每个fold记录: Spearman, 输出范围, Top-10召回率
- 选择Spearman最高且输出范围>1.0的配置

