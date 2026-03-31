# ESM2序列模型实验

## 概述

本实验尝试改进ESM2特征的使用方式，从简单的**mean pooling**改为**序列建模 + 可学习的注意力池化**。

**核心思路：** 保留ESM2的完整序列级表示（不做mean pooling），使用BiGRU或TCN捕捉序列依赖关系，再用注意力机制自动学习聚焦关键残基。

---

## 实验设计

### 1. 数据准备

- **输入特征：** 从头提取ESM2序列级embeddings
  - 模型：`esm2_t33_650M_UR50D` (650M参数)
  - 输出：每个残基的1280维表示
  - 格式：`(36, seq_len, 1280)` → padding到 `(36, 100, 1280)`
  - 序列长度：80-100 aa，平均 90.2 aa

- **标签：** NTD蛋白活性 (sensing_fold)
- **样本数：** 36个

### 2. 模型架构

#### 方案1：BiGRU + 注意力池化

```
Input (batch, 100, 1280)
  ↓
Linear projection (1280 → 128)
  ↓
BiGRU (hidden_size=128, num_layers=1)
  ↓
Attention pooling (learned)
  ↓
MLP (256 → 64 → 1)
  ↓
Scalar output
```

- **参数量：** 378,882

#### 方案2：TCN + 注意力池化

```
Input (batch, 100, 1280)
  ↓
Linear projection (1280 → 128)
  ↓
TCN (2 layers, kernel_size=3, dilation=[1, 2])
  ↓
Attention pooling (learned)
  ↓
MLP (128 → 64 → 1)
  ↓
Scalar output
```

- **参数量：** 369,538

#### 注意力池化机制

```python
class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x, mask):
        # x: (batch, seq_len, hidden_dim)
        attn_scores = self.attention(x)  # (batch, seq_len, 1)
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)  # mask padding
        attn_weights = softmax(attn_scores, dim=1)
        pooled = weighted_sum(attn_weights, x)  # (batch, hidden_dim)
        return pooled
```

注意力池化的优势：
- 自动学习哪些残基对活性预测更重要
- 避免简单mean pooling丢失位置信息
- 可解释性：可视化注意力权重

### 3. 训练设置

- **交叉验证：** 5-fold KFold
- **优化器：** Adam (lr=0.001, weight_decay=1e-4)
- **损失函数：** MSE
- **正则化：**
  - Dropout: 0.4 (较强)
  - L2 weight decay: 1e-4
  - 早停 (patience=30)
- **批大小：** 8
- **最大轮数：** 200
- **评估指标：** Spearman相关系数

---

## 实验结果

### 5-fold交叉验证结果

| Model | Architecture | Parameters | Train Spearman | Val Spearman |
|-------|-------------|------------|----------------|--------------|
| **Baseline: ESM2+NN (Mean Pooling)** | Mean Pooling → MLP | ~378K | 0.739 ± 0.046 | **0.262 ± 0.300** |
| **TCN + Attention** | Linear → TCN → Attention → MLP | 369,538 | 0.343 ± 0.256 | 0.260 ± 0.254 |
| **BiGRU + Attention** | Linear → BiGRU → Attention → MLP | 378,882 | 0.320 ± 0.243 | 0.217 ± 0.266 |

### 详细结果

#### BiGRU + Attention Pooling
```
Fold 1: Train=0.795, Val=-0.238
Fold 2: Train=0.192, Val=0.464
Fold 3: Train=0.287, Val=0.357
Fold 4: Train=0.200, Val=0.071
Fold 5: Train=0.124, Val=0.429

平均: Train=0.320 ± 0.243, Val=0.217 ± 0.266
```

#### TCN + Attention Pooling
```
Fold 1: Train=0.827, Val=-0.095
Fold 2: Train=0.220, Val=0.464
Fold 3: Train=0.361, Val=0.429
Fold 4: Train=0.214, Val=0.000
Fold 5: Train=0.095, Val=0.500

平均: Train=0.343 ± 0.256, Val=0.260 ± 0.254
```

### 相对Baseline的改进

- **BiGRU + Attention:** -0.045 (-17.3%) ❌
- **TCN + Attention:** -0.002 (-0.9%) ≈

---

## 结论分析

### 主要发现

1. **TCN + Attention与Baseline性能几乎相同** (0.260 vs 0.262)
   - 差异在统计误差范围内
   - 未带来显著改进

2. **BiGRU + Attention表现不如Baseline** (0.217 vs 0.262)
   - 性能下降约17%
   - BiGRU可能过度参数化

3. **过拟合仍然严重**
   - Baseline: Train=0.739, Val=0.262 (gap=0.477)
   - BiGRU: Train=0.320, Val=0.217 (gap=0.103)
   - TCN: Train=0.343, Val=0.260 (gap=0.083)
   - 序列模型的gap反而更小，可能因为欠拟合

4. **跨fold稳定性差**
   - 所有模型的标准差都很大 (±0.25-0.30)
   - 表明样本量太小，评估不稳定

### 为什么序列模型没有改进？

#### 1. 数据规模不足
- 只有36个样本，无法充分训练序列模型
- BiGRU/TCN需要更多数据才能学习有意义的序列模式
- 简单模型（mean pooling）在小数据上更稳健

#### 2. 任务特性
- 蛋白活性预测可能不需要精细的序列建模
- 全局平均信息（mean pooling）已经足够
- ESM2预训练已经编码了序列信息，无需再次建模

#### 3. 模型复杂度 vs 样本量
- 序列模型的额外参数没有带来收益
- 注意力机制可能学不到可靠的模式
- 过度正则化（Dropout=0.4）限制了表达能力

#### 4. 特征预提取的局限
- ESM2 embeddings是冻结的，无法微调
- 序列模型只能在固定特征上学习聚合方式
- 无法与底层表示协同优化

### 建议

#### 短期（当前数据规模）
1. **继续使用Mean Pooling + NN**
   - 简单、稳定、效果好
   - 参数少，不易过拟合

2. **不推荐序列模型**
   - 额外复杂度没有收益
   - 需要更多数据才能体现优势

#### 中期（如果能获得更多数据）
1. **重新评估序列模型**
   - 100+样本时，BiGRU/TCN可能有优势
   - 注意力可视化可提供生物学洞察

2. **尝试更轻量级的聚合方式**
   - Weighted mean (可学习的固定权重)
   - Max + Mean concatenation
   - Self-attention (单层)

#### 长期
1. **端到端微调ESM2**
   - 需要更多数据和计算资源
   - 使用LoRA等参数高效微调方法
   - 可能带来显著改进

2. **数据增强**
   - 突变生成
   - 同源序列挖掘
   - 迁移学习

---

## 文件结构

```
ESM2_Sequence_Models/
├── extract_esm2_sequences.py      # 从头提取ESM2序列特征
├── models.py                       # BiGRU和TCN模型定义
├── train_sequence_models.py        # 训练脚本（5-fold CV）
├── compare_with_baseline.py        # 与baseline对比
├── features/
│   ├── esm2_sequence_embeddings.npy   # (36, 100, 1280)
│   ├── sequence_lengths.npy           # (36,)
│   └── sequence_info.csv              # 序列名称和长度
├── results/
│   ├── BiGRU_Attention_results.json
│   ├── BiGRU_Attention_learning_curves.png
│   ├── BiGRU_Attention_fold{1-5}_best.pth
│   ├── TCN_Attention_results.json
│   ├── TCN_Attention_learning_curves.png
│   ├── TCN_Attention_fold{1-5}_best.pth
│   ├── model_comparison.csv
│   ├── baseline_comparison.csv
│   └── baseline_comparison.png
└── README.md                       # 本文件
```

---

## 复现步骤

### 1. 提取序列级ESM2特征
```bash
python extract_esm2_sequences.py
```

输出：
- `features/esm2_sequence_embeddings.npy`
- `features/sequence_lengths.npy`
- `features/sequence_info.csv`

### 2. 训练序列模型
```bash
python train_sequence_models.py
```

训练BiGRU和TCN，使用5-fold交叉验证，输出：
- 训练日志（实时打印）
- 模型权重（每个fold的最佳模型）
- 学习曲线图
- JSON结果文件

### 3. 对比Baseline
```bash
python compare_with_baseline.py
```

输出：
- `results/baseline_comparison.csv`
- `results/baseline_comparison.png`
- 终端打印详细对比分析

---

## 关键代码片段

### 注意力池化实现

```python
class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x, mask=None):
        # x: (batch, seq_len, hidden_dim)
        attn_scores = self.attention(x).squeeze(-1)  # (batch, seq_len)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, seq_len)
        pooled = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, hidden_dim)

        return pooled
```

### BiGRU模型

```python
class BiGRUModel(nn.Module):
    def __init__(self, input_dim=1280, hidden_dim=128, num_layers=1, dropout=0.4):
        super(BiGRUModel, self).__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.bigru = nn.GRU(hidden_dim, hidden_dim, num_layers,
                           batch_first=True, bidirectional=True, dropout=dropout)
        self.attention = AttentionPooling(2 * hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x, lengths):
        x = F.relu(self.input_proj(x))
        packed_x = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(),
                                                     batch_first=True, enforce_sorted=False)
        packed_out, _ = self.bigru(packed_x)
        x, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)

        mask = torch.arange(x.size(1), device=x.device).expand(x.size(0), -1) < lengths.unsqueeze(1)
        x = self.attention(x, mask)

        return self.mlp(x)
```

---

## 局限性

1. **样本量极小** (36个)
   - 无法充分训练复杂模型
   - 交叉验证结果不稳定
   - 统计功效不足

2. **特征冻结**
   - ESM2 embeddings无法微调
   - 只能学习聚合策略
   - 限制了模型表达能力

3. **评估指标单一**
   - 仅使用Spearman相关系数
   - 未评估预测误差（MAE、RMSE）
   - 未分析预测值分布

4. **生物学解释不足**
   - 未可视化注意力权重
   - 未分析关键残基
   - 缺乏与已知功能位点的对比

---

## 未来工作

### 1. 数据扩展
- 收集更多NTD蛋白样本
- 利用突变数据增强
- 迁移学习（使用相关任务预训练）

### 2. 模型改进
- 端到端微调ESM2（使用LoRA）
- 尝试Transformer encoder + cross-attention
- 集成多个序列模型

### 3. 特征工程
- 结合结构特征（AF3 pair embeddings）
- 添加序列保守性信息（MSA特征）
- 使用多尺度ESM2特征（多层拼接）

### 4. 可解释性
- 可视化注意力权重
- 分析关键残基
- 与实验数据验证

---

## 参考

- **ESM2论文:** Lin et al. "Evolutionary-scale prediction of atomic-level protein structure with a language model." Science (2023)
- **注意力机制:** Vaswani et al. "Attention is all you need." NeurIPS (2017)
- **TCN:** Bai et al. "An empirical evaluation of generic convolutional and recurrent networks for sequence modeling." arXiv (2018)
- **BiGRU:** Cho et al. "Learning phrase representations using RNN encoder-decoder for statistical machine translation." EMNLP (2014)

---

**实验日期:** 2025-11-11
**随机种子:** 42
**GPU:** CUDA enabled
