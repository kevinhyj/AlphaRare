# 混合损失函数使用指南

## 📁 新增文件

### 1. `ranking_losses.py` - 损失函数模块
包含三个损失函数类:
- `PairwiseRankingLoss`: 成对排序损失
- `ListwiseRankingLoss`: ListNet排序损失  
- `HybridLoss`: 混合损失 (MSE + Ranking)

### 2. `train_seed42_hybrid_loss.py` - 完整训练脚本
使用混合损失训练5-fold模型，包含:
- 实时监控预测值范围
- 保存损失配置
- 详细的训练日志

### 3. `test_hybrid_loss_quick.py` - 快速测试脚本
对比MSE Loss vs Hybrid Loss的效果

## 🚀 使用步骤

### 步骤1: 快速验证效果 (推荐先做)

```bash
cd /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN

# 运行快速测试 (约5-10分钟)
/data4/huangyanjie/miniconda3/envs/dl_hw1/bin/python3 test_hybrid_loss_quick.py
```

**预期输出:**
- MSE Loss: 预测范围 0.03-0.05
- Hybrid Loss: 预测范围 0.5-1.5 (扩大10-30倍)
- Spearman相关可能略有提升

### 步骤2: 完整5-Fold训练

如果快速测试效果好，运行完整训练:

```bash
cd /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN

# 后台运行完整训练 (约1-2小时)
nohup /data4/huangyanjie/miniconda3/envs/dl_hw1/bin/python3 -u train_seed42_hybrid_loss.py \
  > train_hybrid_loss.log 2>&1 &

# 监控训练进度
tail -f train_hybrid_loss.log
```

**输出文件:**
- `results/seed42_hybrid_loss_topk8/fold{1-5}_best.pth` - 5个模型
- `results/seed42_hybrid_loss_topk8/training_summary.pkl` - 训练摘要
- `train_hybrid_loss.log` - 完整日志

### 步骤3: 使用新模型预测10,874个候选序列

修改之前的预测脚本，加载新模型:

```python
# 在 predict_with_5fold_ensemble.py 中修改模型路径
model_dir = Path('results/seed42_hybrid_loss_topk8')  # 使用新模型

# 加载模型时处理新的checkpoint格式
checkpoint = torch.load(model_path, map_location=device)
if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  Fold {fold_idx}: Val Rho = {checkpoint['val_rho']:.4f}, "
          f"Pred Range = {checkpoint['val_range']:.4f}")
else:
    # 兼容旧格式
    model.load_state_dict(checkpoint)
```

## ⚙️ 超参数调优

如果想调整损失函数配置，修改 `train_seed42_hybrid_loss.py` 中的 `loss_config`:

```python
loss_config = {
    'mse_weight': 0.3,        # MSE权重 (推荐: 0.2-0.4)
    'ranking_weight': 0.7,    # Ranking权重 (推荐: 0.6-0.8)
    'margin': 0.5,            # 排序间隔 (推荐: 0.3-1.0)
    'diff_threshold': 0.5,    # 差异阈值 (推荐: 0.3-0.8)
}
```

**调优建议:**
1. **更注重排序**: 提高 `ranking_weight` 到 0.8
2. **更注重数值**: 提高 `mse_weight` 到 0.5
3. **扩大预测范围**: 增大 `margin` 到 1.0
4. **只关注高活性**: 增大 `diff_threshold` 到 1.0

## 📊 评估指标

训练时会监控以下指标:

1. **Spearman相关**: 主要评价指标（越高越好）
2. **预测值范围**: `max(pred) - min(pred)` (应该 >1.0)
3. **MSE分量**: MSE损失部分
4. **Ranking分量**: 排序损失部分

## 🎯 预期效果

### 原始MSE Loss
```
预测值范围: [2.1036, 2.1378] (0.034)
Spearman: 0.5976 ± 0.1872
问题: 输出严重压缩，无法有效区分样本
```

### 混合损失 (MSE 30% + Ranking 70%)
```
预测值范围: [1.5, 3.0] (预期1.5左右)  ✓ 扩大40倍
Spearman: 0.60-0.65 (预期略有提升)
改善: 预测值分布更合理，高活性样本排名更准确
```

## 🔍 验证方法

训练完成后，检查36个训练样本的预测排名:

```bash
# 使用新模型预测10,874个候选序列
cd /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction

# 修改predict_with_5fold_ensemble.py使用新模型路径
# 然后运行预测...

# 检查训练样本排名
python analyze_training_samples_ranking.py
```

**期望改善:**
- 高活性样本 (>2.5) 平均排名从37% → 前25%
- 真实活性最高的样本进入Top 5%
- 预测值与真实值的数值差距缩小

## 📝 注意事项

1. **兼容性**: 新模型checkpoint格式包含额外信息，需要修改加载代码
2. **训练时间**: 混合损失训练时间略长 (增加10-20%)
3. **内存占用**: PairwiseRankingLoss需要计算样本对矩阵，batch_size较大时注意内存
4. **收敛速度**: 可能比MSE慢，建议增加patience或epoch数

## 🐛 故障排查

### 问题1: 预测值范围仍然很小 (<0.5)

**解决方案:**
- 增大 `ranking_weight` 到 0.8-0.9
- 增大 `margin` 到 1.0
- 减小 `diff_threshold` 到 0.3

### 问题2: Spearman相关下降

**解决方案:**
- 增大 `mse_weight` (保持数值准确性)
- 减小 `margin` (更宽松的排序要求)
- 检查是否过拟合

### 问题3: 训练不稳定/Loss爆炸

**解决方案:**
- 降低learning rate到0.0005
- 增加weight_decay到1e-4
- 使用梯度裁剪: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`

## 📚 进一步优化

如果混合损失效果仍不理想，可以尝试:

1. **方案5: 重采样高活性样本**
```python
# 在train_fold中添加
from torch.utils.data import WeightedRandomSampler

train_labels = torch.tensor([item['label'] for item in train_data])
weights = torch.ones(len(train_labels))
weights[train_labels > 2.5] = 3.0  # 高活性样本3倍权重

sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
train_loader = DataLoader(train_dataset, batch_size=8, sampler=sampler, ...)
```

2. **温度缩放 (Temperature Scaling)**
```python
# 在模型forward中添加
predictions = self.predictor(graph_emb) / temperature  # temperature=0.5
```

3. **对抗训练 (Advanced)**
- 添加噪声扰动
- 增强模型鲁棒性

---

**作者**: Claude Code  
**日期**: 2024-11-14  
**版本**: 1.0
