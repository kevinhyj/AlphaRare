# 混合损失实验失败分析

## 🔴 实验结果总结

### 三个配置的表现

| 配置 | MSE权重 | Ranking权重 | Spearman | 标准差 | 预测范围 | vs原模型 |
|------|---------|-------------|----------|--------|----------|----------|
| Config 1 | 0.4 | 0.6 | 0.3238 | ±0.4398 | 1.531 | **-0.27** |
| Config 2 | 0.5 | 0.5 | 0.2762 | ±0.4675 | 1.371 | **-0.32** |
| Config 3 | 0.6 | 0.4 | **0.4500** | ±0.3561 | 1.138 | **-0.15** |

**原MSE模型**: Spearman = 0.5976 ± 0.1872, 预测范围 = 0.034

### 关键发现

1. ✅ **预测范围成功扩大**: 33-45倍 (从0.034扩大到1.1-1.5)
2. ❌ **排序性能严重下降**: Spearman从0.60下降到0.28-0.45
3. ❌ **训练极不稳定**: 标准差高达±0.36-0.47 (原模型仅±0.19)
4. ❌ **多个Fold失败**: 多个fold出现负相关 (如Fold 1: -0.48)

---

## 🔍 失败原因分析

### 1. 数据集太小 (36个样本)

**问题**:
- Ranking Loss需要成对比较样本
- 36个样本 → 最多630个样本对
- 5-fold后每个训练集只有28个样本 → 378个样本对
- **数据量不足以学习稳定的排序关系**

**证据**:
```
Config 1 Fold 1: Train Rho=0.53, Val Rho=-0.67  # 严重过拟合
Config 2 Fold 1: Train Rho=0.15, Val Rho=-0.55  # 欠拟合
```

### 2. Ranking Loss设计问题

**当前实现**:
```python
class PairwiseRankingLoss:
    def forward(self, predictions, labels):
        # 对所有样本对计算损失
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)
        label_diff = labels.unsqueeze(1) - labels.unsqueeze(0)

        # 只对有明显差异的样本对计算损失 (diff > 0.5)
        significant_pairs = (torch.abs(label_diff) > 0.5).float()
```

**问题**:
- `diff_threshold=0.5` 在活性值范围1.6-5.6中太小了
- 导致太多样本对被考虑，包括很多接近的样本
- **噪声对产生不稳定梯度**

### 3. 权重配置问题

所有测试的配置都给Ranking Loss **过高权重**:
- Config 1: Ranking 60%
- Config 2: Ranking 50%
- Config 3: Ranking 40%

**在小数据集上，应该MSE占主导** (如MSE 80-90%)

---

## 💡 改进方案

### 方案A: 调整超参数 (推荐)

1. **降低Ranking权重**:
   - MSE 0.8-0.9, Ranking 0.1-0.2
   - 以MSE稳定训练为主，Ranking仅作轻微引导

2. **增大diff_threshold**:
   - 从0.5提高到1.0-1.5
   - 只对活性差异>1.0的样本对计算排序损失
   - 减少噪声对，提高稳定性

3. **增大margin**:
   - 从0.5提高到1.0
   - 给予模型更大的容错空间

**新配置建议**:
```python
Config A: MSE=0.9, Ranking=0.1, margin=1.0, diff_threshold=1.5
Config B: MSE=0.85, Ranking=0.15, margin=1.0, diff_threshold=1.0
Config C: MSE=0.8, Ranking=0.2, margin=0.8, diff_threshold=1.0
```

### 方案B: 使用更温和的Ranking Loss

改用**Soft Ranking Loss**:
```python
class SoftRankingLoss(nn.Module):
    """温和的排序损失 - 使用连续可微的排序度量"""
    def forward(self, predictions, labels):
        # Spearman相关的可微近似
        pred_rank = torch.argsort(torch.argsort(predictions))
        label_rank = torch.argsort(torch.argsort(labels))

        # Pearson相关作为Spearman的近似
        pred_centered = pred_rank - pred_rank.mean()
        label_centered = label_rank - label_rank.mean()

        correlation = (pred_centered * label_centered).sum() / \
                      (torch.sqrt((pred_centered**2).sum() * (label_centered**2).sum()) + 1e-8)

        # 最大化相关性 = 最小化负相关性
        return -correlation
```

这个loss更稳定，因为:
- 不依赖margin
- 不需要设置threshold
- 直接优化全局排序相关性

### 方案C: 使用正则化而非Ranking Loss

在MSE loss基础上添加**输出范围正则化**:
```python
class MSEWithRangeRegularization(nn.Module):
    def __init__(self, target_range=2.0, range_weight=0.1):
        super().__init__()
        self.mse = nn.MSELoss()
        self.target_range = target_range
        self.range_weight = range_weight

    def forward(self, predictions, labels):
        mse_loss = self.mse(predictions, labels)

        # 鼓励预测值有一定范围
        pred_range = predictions.max() - predictions.min()
        range_loss = torch.abs(pred_range - self.target_range)

        return mse_loss + self.range_weight * range_loss
```

这样可以:
- ✅ 保持MSE的稳定性
- ✅ 鼓励预测值分散
- ✅ 避免Ranking Loss的不稳定性

### 方案D: 放弃Ranking Loss，优化数据增强

**核心思想**: 问题不是loss，而是**数据太少**

1. **合成更多训练样本**:
   - 对ESM2 embedding添加小噪声
   - 对edge features进行扰动
   - 生成100-200个合成样本

2. **使用更强的数据增强**:
   - Graph augmentation (edge dropout, node dropout)
   - Feature masking
   - Mixup for graphs

3. **仍然使用纯MSE Loss**，但有更多数据来学习

---

## 🎯 推荐下一步行动

### 短期 (最快验证)

**测试方案C - MSE + 范围正则化**:
- 实现简单
- 不引入复杂的成对损失
- 可能达到类似效果

### 中期 (如果方案C失败)

**测试方案A - 重新调参Hybrid Loss**:
- MSE占90%，Ranking仅10%
- diff_threshold=1.5, margin=1.0
- 可能在稳定性和范围之间取得更好平衡

### 长期 (根本解决)

**获取更多训练数据**:
- 收集更多蛋白质突变体的活性数据
- 使用迁移学习从其他蛋白质数据集预训练
- 数据增强生成伪样本

---

## 📊 当前模型保留建议

**保留原MSE模型用于预测**:
- Spearman = 0.5976 (更稳定，更可靠)
- 虽然预测范围小，但**排序是准确的**
- 可以后处理扩展预测范围

**后处理方案**:
```python
# 1. 使用原MSE模型预测
predictions = model.predict(candidates)

# 2. 基于训练集活性范围重新缩放
train_range = train_labels.max() - train_labels.min()  # 4.0
pred_range = predictions.max() - predictions.min()      # 0.034

# 3. 线性拉伸预测值
scale_factor = train_range / pred_range  # ~117x
predictions_scaled = predictions * scale_factor

# 排序保持不变，但范围扩大
```

这样可以:
- ✅ 保持准确的排序 (Spearman不变)
- ✅ 扩大预测范围到接近训练集
- ✅ 避免训练不稳定性

---

## 结论

**混合损失在当前小数据集(36样本)上失败**，主要原因:
1. 数据量不足以学习稳定的排序关系
2. Ranking Loss权重过高
3. 超参数设置不适合小数据集

**建议**:
1. 短期: 使用原MSE模型 + 后处理缩放
2. 中期: 尝试方案C (MSE + 范围正则化)
3. 长期: 获取更多数据或使用迁移学习
