# NTD蛋白活性预测 - 系统化实验总结报告

## 实验概述

本报告总结了所有特征类型和模型类型的组合实验结果。

**实验日期**: 2025-11-10
**样本数量**: 36个NTD蛋白变体
**评估方法**: 5折交叉验证
**评估指标**: Spearman相关系数

---

## 实验设计

### 特征类型

1. **AF3 Features** (来自AlphaFold3)
   - **Single**: 384维，单残基表示（mean pooling）
   - **Pair**: 256维，残基对表示（mean + max pooling）
   - **Combined**: 640维 (Single + Pair)

2. **ESM2 Features** (来自ESM2语言模型)
   - **Single**: 1280维，序列表示
   - ⚠️ ESM2 没有 pair embeddings（纯序列模型）

3. **AF3+ESM2 Features** (组合特征)
   - **Single**: 1664维 (AF3_single 384 + ESM2 1280)
   - **Combined**: 1920维 (AF3_combined 640 + ESM2 1280)

### 模型类型

1. **Neural Network (NN)**: 多层感知机，256→128→64
2. **Random Forest (RF)**: 100棵树，max_depth=5

---

## 实验结果排名

### Top 5 最佳模型

| 排名 | 特征 | 模型 | 维度 | 验证集Spearman | 标准差 |
|------|------|------|------|---------------|--------|
| 🥇 1 | **ESM2_Single** | **NN** | 1280 | **+0.262** | ±0.344 |
| 🥈 2 | ESM2_Single | RF | 1280 | +0.143 | ±0.362 |
| 🥉 3 | AF3_ESM2_Single | NN | 1664 | +0.045 | ±0.116 |
| 4 | AF3_ESM2_Single | RF | 1664 | +0.002 | ±0.291 |
| 5 | AF3_ESM2_Combined | RF | 1920 | -0.048 | ±0.278 |

### Bottom 5 最差模型

| 排名 | 特征 | 模型 | 维度 | 验证集Spearman | 标准差 |
|------|------|------|------|---------------|--------|
| 8 | AF3_ESM2_Combined | NN | 1920 | -0.176 | ±0.273 |
| 9 | AF3_Combined | RF | 640 | -0.186 | ±0.339 |
| 10 | AF3_Single | RF | 384 | -0.264 | ±0.403 |
| 11 | AF3_Pair | NN | 256 | -0.298 | ±0.314 |
| 12 | **AF3_Combined** | **NN** | 640 | **-0.352** | ±0.193 |

---

## 关键发现

### 1. 🏆 ESM2序列特征表现最好

```
ESM2_Single + NN: Spearman = 0.262 (最佳)
ESM2_Single + RF: Spearman = 0.143 (第二)
```

**为什么？**
- ESM2在2.5亿蛋白质序列上预训练
- 学习到了丰富的序列进化模式和功能关系
- 1280维特征虽然高，但包含更多有用信息

---

### 2. 😞 AF3 Pair Embeddings 没有帮助

```
AF3_Single:   -0.083 (NN)
AF3_Pair:     -0.298 (NN)  ← 更差！
AF3_Combined: -0.352 (NN)  ← 最差！
```

**为什么Pair失败？**

#### a) 信息压缩损失
```
Pair embeddings: (99, 99, 128) = 1.2M 数字
聚合后:          (256,)         = 256 数字
压缩比: 4,900倍！
```
简单的mean+max pooling丢失了大量空间相互作用细节。

#### b) 特征复杂度 vs 数据量
```
36个样本 vs 640维特征 (AF3_Combined)
= 每个特征维度只有0.056个样本

模型无法学习有效模式，只能记住训练数据
```

#### c) 过拟合严重
```
AF3_Combined + NN:
训练集: 0.689
验证集: -0.352
差距:   1.04  ← 严重过拟合
```

---

### 3. 🔬 神经网络 vs 随机森林

**在ESM2特征上：NN更好**
```
ESM2_Single + NN: 0.262  ✓
ESM2_Single + RF: 0.143
```

**在AF3特征上：表现接近**
```
AF3_Single + NN: -0.083
AF3_Single + RF: -0.264

AF3_Pair + RF:  -0.079  (略好)
AF3_Pair + NN:  -0.298
```

**结论**:
- 高质量特征（ESM2）: NN能更好地学习
- 低质量特征（AF3 pair）: RF更稳健

---

### 4. 📊 特征组合没有改进

```
AF3_single (384维):      -0.083
AF3_ESM2_single (1664维): 0.045   (+0.128)  ← 略有改进

ESM2_single (1280维):       0.262  ✓ 最好
AF3_ESM2_combined (1920维): -0.176  ← 反而变差！
```

**为什么组合反而变差？**
- 增加维度 → 增加过拟合风险
- AF3特征可能引入噪声
- 36个样本不足以利用高维特征的优势

---

### 5. ⚠️ 所有模型都过拟合

| 模型 | 训练集Spearman | 验证集Spearman | 差距 |
|------|---------------|---------------|-----|
| ESM2_Single + NN | 0.976 | 0.262 | 0.714 |
| AF3_Combined + NN | 0.689 | -0.352 | 1.041 |

**即使最佳模型也严重过拟合！**

---

## 与之前最佳模型对比

| 模型 | 验证集Spearman | 备注 |
|------|---------------|------|
| **ESM2_Single + NN** (新) | **0.262** | 🏆 新的最佳 |
| AF3_CV (之前最佳) | 0.24 (测试集) | 之前的最佳 |
| AF3_Single + NN (本次) | -0.083 | 交叉验证结果 |

⚠️ **注意**: 之前的0.24是测试集结果，本次0.262是交叉验证平均。不能直接比较！

---

## 详细分析：为什么ESM2最好？

### ESM2的优势

1. **预训练规模**
   ```
   数据: 2.5亿蛋白质序列
   任务: 遮盖语言模型（预测被遮盖的氨基酸）
   学到: 氨基酸共现模式、保守性、功能域
   ```

2. **序列层面的模式**
   ```
   ESM2关注:
   - 氨基酸组成
   - 保守位点
   - 功能motif
   - 进化信号

   这些可能与NTD活性直接相关！
   ```

3. **特征维度适中**
   ```
   1280维: 足够丰富，但不会太高维导致过拟合
   384维(AF3): 可能信息不足
   1920维(Combined): 对36样本过高
   ```

### AF3为什么不如ESM2？

AF3是为**结构预测**设计的，不是为**功能预测**。

```
AF3的目标: 预测3D坐标
  ↓
Single/Pair embeddings: 编码结构信息
  ↓
对活性预测: 结构信息可能不够直接

ESM2的目标: 理解序列-功能关系
  ↓
Embeddings: 编码功能相关模式
  ↓
对活性预测: 更直接相关
```

**类比**:
- AF3像建筑设计图（结构）
- ESM2像功能说明书（用途）
- 预测性能时，说明书更有用

---

## 实验矩阵总结

### 按特征来源分类

#### AF3 Features
| 特征 | NN | RF | 最佳 |
|------|----|----|------|
| Single (384) | -0.083 | -0.264 | NN |
| Pair (256) | -0.298 | -0.079 | **RF** |
| Combined (640) | -0.352 | -0.186 | RF |

**结论**: AF3特征整体表现差，Pair没有帮助

#### ESM2 Features
| 特征 | NN | RF | 最佳 |
|------|----|----|------|
| Single (1280) | **0.262** 🏆 | 0.143 | **NN** |

**结论**: ESM2 + NN是最佳组合

#### AF3+ESM2 Features
| 特征 | NN | RF | 最佳 |
|------|----|----|------|
| Single (1664) | 0.045 | 0.002 | NN |
| Combined (1920) | -0.176 | -0.048 | RF |

**结论**: 组合特征没有超越纯ESM2

---

## 建议和下一步

### 1. 🎯 使用ESM2作为主要特征

```python
# 推荐配置
features = ESM2_embeddings  # 1280维
model = NeuralNetwork()
expected_performance = Spearman ~ 0.26
```

### 2. 💡 改进Pair Embeddings使用方法

当前方法太简单：
```python
# 当前
pair_mean = np.mean(pair_emb, axis=(0,1))  # 全局平均
pair_max = np.max(pair_emb, axis=(0,1))    # 全局最大
```

改进方案：
```python
# 方案1: 图神经网络
graph = build_protein_graph(single, pair)
features = GNN(graph)

# 方案2: 注意力机制
attention = learn_important_contacts(pair)
features = weighted_aggregation(pair, attention)

# 方案3: 只保留关键接触
contact_mask = predict_contacts(pair)  # <8Å
features = pair[contact_mask].mean()
```

### 3. 📈 增加训练数据（最重要！）

```
当前: 36个样本
目标: 至少200-500个样本

方法:
- 收集更多湿实验数据
- 半监督学习
- 迁移学习（从其他蛋白质任务）
- 数据增强（序列突变）
```

### 4. 🔧 模型优化

```python
# 针对ESM2特征优化
- 使用更深的网络
- 尝试Transformer架构
- 集成学习（多模型平均）
- 贝叶斯优化超参数
```

---

## 文件组织

所有实验结果保存在:
```
NTD_experiment/Systematic_Experiments/
├── features/                    # 所有特征文件
│   ├── af3_single.csv
│   ├── af3_pair.csv
│   ├── af3_combined.csv
│   ├── esm2_single.csv
│   ├── af3_esm2_single.csv
│   └── af3_esm2_combined.csv
│
├── AF3_Features/
│   ├── single/
│   │   ├── NN/results.json
│   │   └── RF/results.json
│   ├── pair/
│   └── combined/
│
├── ESM2_Features/
│   └── single/
│       ├── NN/results.json
│       └── RF/results.json
│
├── AF3_ESM2_Features/
│   ├── single/
│   └── combined/
│
├── all_results_summary.csv      # 汇总CSV
├── all_results_comparison.png   # 对比图
└── SUMMARY_REPORT.md            # 本报告
```

---

## 最终结论

### ✅ 有效策略
1. **使用ESM2序列特征** (Spearman = 0.262)
2. **神经网络模型** (在ESM2上优于RF)
3. **适度的特征维度** (1280维平衡了信息量和过拟合)

### ❌ 无效策略
1. **AF3 Pair embeddings** (当前聚合方法)
2. **高维特征组合** (1920维过拟合)
3. **AF3结构特征** (对活性预测间接)

### 🔬 核心瓶颈
**数据量不足！** 36个样本是所有问题的根源。

即使最佳模型（ESM2+NN）也：
- 训练集: 0.976 (几乎完美)
- 验证集: 0.262 (中等)
- 差距: 0.714 (严重过拟合)

### 🎯 最佳实践
```
特征: ESM2_Single (1280维)
模型: Neural Network
性能: Spearman = 0.26 ± 0.34
用途: 候选筛选的初步参考（不可作为唯一依据）
```

---

**报告生成日期**: 2025-11-10
**实验完成时间**: ~10分钟（12个实验）
**总样本数**: 36
**总实验数**: 12 (6特征 × 2模型)
