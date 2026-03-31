# 混合损失训练状态

## 🚀 训练已启动

**启动时间**: 2024-11-14 约12:58
**预计完成**: 1-2小时后
**进程状态**: ✓ 运行中

## 📊 初步观察 (Epoch 10)

### 预测范围变化

| 阶段 | 训练集范围 | 验证集范围 | 对比原MSE |
|------|-----------|-----------|----------|
| Epoch 1 | 0.031 | 0.016 | 与原MSE相当 |
| Epoch 10 | **0.134** | **0.129** | **扩大约4倍** ✓ |

**趋势**: 预测范围正在快速扩大！

### 损失函数分解

```
Epoch 10:
  总损失 = 0.5600
  ├─ MSE分量 = 0.8662 (30%权重)
  └─ Ranking分量 = 0.4287 (70%权重)
  
训练集 Spearman = 0.4751
验证集 Spearman = 0.0000 (仍在优化中)
```

## 📁 输出文件位置

训练完成后会生成：

```
results/seed42_hybrid_loss_topk8/
├── fold1_best.pth          # Fold 1最佳模型
├── fold2_best.pth          # Fold 2最佳模型
├── fold3_best.pth          # Fold 3最佳模型
├── fold4_best.pth          # Fold 4最佳模型
├── fold5_best.pth          # Fold 5最佳模型
└── training_summary.pkl    # 训练摘要
```

每个模型包含：
- `model_state_dict`: 模型参数
- `val_rho`: 验证集Spearman相关
- `val_range`: 验证集预测值范围
- `loss_config`: 损失函数配置
- `epoch`: 最佳epoch

## 🔍 监控训练进度

### 方法1: 实时日志
```bash
tail -f /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/train_hybrid_loss.log
```

### 方法2: 监控脚本
```bash
bash /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/monitor_hybrid_training.sh
```

### 方法3: 查看最新进度
```bash
tail -30 /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/train_hybrid_loss.log
```

## 🎯 关注指标

训练过程中重点关注：

1. **预测值范围 (Range)**
   - 目标: >1.0 (目前0.129，还在上升)
   - 原MSE模型: 0.034
   - 预期最终: 1.5-2.0

2. **Spearman相关**
   - 目标: >0.60
   - 原MSE模型: 0.5976
   - 预期最终: 0.60-0.65

3. **损失函数稳定性**
   - MSE分量应该下降
   - Ranking分量应该下降
   - 总损失应该稳步降低

## 📈 预期训练曲线

```
Epoch 1-30:   快速下降，预测范围快速扩大
Epoch 30-80:  稳定优化，Spearman相关提升
Epoch 80-150: 微调，可能触发early stopping

最佳模型通常在Epoch 50-100之间
```

## ⏰ 时间估算

- 每个Fold: 约15-25分钟
- 5个Folds: 约1.5-2小时
- 当前进度: Fold 1 / 5

## ✅ 下一步操作

训练完成后：

1. **查看结果摘要**
```bash
grep "Best Val Rho:" train_hybrid_loss.log
grep "平均:" train_hybrid_loss.log
```

2. **使用新模型预测10,874候选序列**
```bash
# 修改predict_with_5fold_ensemble.py
model_dir = Path('results/seed42_hybrid_loss_topk8')
```

3. **对比原模型 vs 新模型**
- 预测值范围对比
- 高活性样本排名对比
- Top-10候选序列对比

---

**状态**: 🟢 训练中
**最后更新**: 2024-11-14 12:59
