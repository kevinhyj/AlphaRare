# with_receptor 实验说明

## 实验目标

对比 **monomer** vs **with_receptor** 的 AF3 embeddings 对 NTD 活性预测的影响。

### 核心变化

| 项目 | monomer (之前) | with_receptor (本实验) |
|------|---------------|----------------------|
| **AF3 数据来源** | `binder_NTD_embeddings/monomer/` | `binder_NTD_embeddings/with_receptor/` |
| **AF3 文件名** | `{name}_monomer_seed-1_embeddings.npz` | `{name}_seed-1_embeddings.npz` |
| **AF3 single** | binder only (80-100残基) | binder + receptor → 提取binder部分 |
| **AF3 pair** | binder × binder | (binder+receptor) × (binder+receptor) → 提取binder×binder |
| **序列长度** | 80-100 (binder) | 237 (binder+receptor) |

### 实验矩阵

**3种节点特征**:
1. `esm2_only`: ESM2 embeddings (1280D)
2. `af3_single_only`: AF3 single embeddings from with_receptor (384D)
3. `esm2_af3_combined`: ESM2 + AF3 single concatenated (1664D)

**3个随机种子**: 42, 123, 456

**交叉验证**: 5-fold CV

**总实验数**: 3 × 3 = **9个实验**

**GPU分配**: 每个实验独占1个GPU (GPU 0-8)

---

## 文件说明

### 核心脚本

1. **`prepare_with_receptor_data.py`**
   - 功能: 准备3种节点特征的图数据
   - 输入: ESM2 embeddings + AF3 with_receptor embeddings
   - 输出: 3个 pickle 文件
     - `data/with_receptor_esm2_only_topk8.pkl`
     - `data/with_receptor_af3_single_only_topk8.pkl`
     - `data/with_receptor_esm2_af3_combined_topk8.pkl`

2. **`train_with_receptor_5fold.py`**
   - 功能: 单个实验的5折交叉验证训练
   - 参数:
     - `--variant`: 节点特征类型
     - `--seed`: 随机种子
     - `--gpu`: GPU编号
   - 输出:
     - `results/with_receptor_{variant}_seed{seed}/fold{1-5}_best.pth`
     - `results/with_receptor_{variant}_seed{seed}/training.log`
     - `results/with_receptor_{variant}_seed{seed}/summary.pkl`

3. **`run_all_with_receptor_experiments.py`**
   - 功能: 并行启动所有9个实验
   - 输出: `logs/with_receptor_parallel/*.log`

4. **`analyze_with_receptor_results.py`**
   - 功能: 汇总并分析所有实验结果
   - 输出: `results/with_receptor_analysis/*.csv`

---

## 运行步骤

### Step 1: 准备数据

```bash
cd /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN

# 准备3种节点特征的图数据
python3 prepare_with_receptor_data.py
```

**预期输出**:
```
✓ 成功处理 36 个样本
✓ 保存到: data/with_receptor_esm2_only_topk8.pkl (约 XX MB)
✓ 保存到: data/with_receptor_af3_single_only_topk8.pkl (约 XX MB)
✓ 保存到: data/with_receptor_esm2_af3_combined_topk8.pkl (约 XX MB)
```

---

### Step 2: 并行启动9个实验

```bash
# 启动所有实验
python3 run_all_with_receptor_experiments.py
```

**交互提示**:
```
总实验数: 9
使用GPU: 0-8

实验列表:
#    变体                      种子     GPU
--------------------------------------------------------------------------------
1    esm2_only                42       0
2    esm2_only                123      1
3    esm2_only                456      2
4    af3_single_only          42       3
5    af3_single_only          123      4
6    af3_single_only          456      5
7    esm2_af3_combined        42       6
8    esm2_af3_combined        123      7
9    esm2_af3_combined        456      8

确认启动所有实验? (y/n): y
```

**后台监控**:
```bash
# 监控所有日志
tail -f logs/with_receptor_parallel/*.log

# 监控特定实验
tail -f logs/with_receptor_parallel/esm2_only_seed42_gpu0.log

# 检查进程
ps aux | grep train_with_receptor_5fold.py

# 检查GPU占用
nvidia-smi
```

---

### Step 3: 等待实验完成

每个实验大约运行时间: **1-2小时** (取决于early stopping)

9个实验并行，总时间: **1-2小时**

---

### Step 4: 分析结果

```bash
# 汇总分析所有实验
python3 analyze_with_receptor_results.py
```

**输出结果**:

1. **完整实验排名**
   ```
   排名   节点特征                  种子     节点维度   平均Rho      标准差
   ---------------------------------------------------------------------------------
   1      esm2_only                42       1280       0.4123       0.0234
   ...
   ```

2. **按节点特征分组统计**
   ```
   节点特征                  节点维度   平均Rho      标准差      最小值      最大值
   ---------------------------------------------------------------------------------
   esm2_only                1280       0.4052       0.0089      0.3965      0.4123
   af3_single_only          384        0.3820       0.0156      0.3687      0.3985
   esm2_af3_combined        1664       0.3912       0.0203      0.3721      0.4098
   ```

3. **统计检验**
   ```
   esm2_only vs af3_single_only: Δ=+0.0232, t=3.456, p=0.0024 **
   esm2_only vs esm2_af3_combined: Δ=+0.0140, t=2.123, p=0.0456 *
   ```

4. **推荐配置**
   ```
   🥇 1. esm2_only (节点维度: 1280)
         平均性能: 0.4052 ± 0.0089
         各种子: seed42=0.4123, seed123=0.4015, seed456=0.4018
   ```

**保存的文件**:
- `results/with_receptor_analysis/all_results.csv`
- `results/with_receptor_analysis/variant_comparison.csv`
- `results/with_receptor_analysis/seed_comparison.csv`

---

## 实验设计细节

### 数据处理

#### with_receptor embedding 提取

```python
# 1. 加载 with_receptor NPZ 文件
data = np.load('{name}_seed-1_embeddings.npz')
# single: (237, 384), pair: (237, 237, 128)

# 2. 提取 binder 部分 (前80-100个残基)
binder_length = len(sequence)  # 从NTD_sequences.csv获取
single_binder = data['single_embeddings'][:binder_length, :]  # (binder_len, 384)
pair_binder = data['pair_embeddings'][:binder_length, :binder_length, :]  # (binder_len, binder_len, 128)
```

#### 节点特征构造

```python
# Variant 1: esm2_only
node_features = esm2_emb  # (seq_len, 1280)

# Variant 2: af3_single_only
node_features = af3_single  # (seq_len, 384)

# Variant 3: esm2_af3_combined
node_features = np.concatenate([esm2_emb, af3_single], axis=1)  # (seq_len, 1664)
```

#### 边特征 (所有变体相同)

```python
# 所有变体都使用 with_receptor 的 AF3 pair embeddings
edge_features = af3_pair  # from with_receptor

# Top-K=8 稀疏图
- 序列邻边: ±1, ±2 (4条边)
- Top-K远程边: 基于L2 norm选择最重要的8条
- 平均边数: ~1000 (vs 完整图 ~8000)
```

### 模型架构

```python
OptimizedGNN(
    num_esm2_layers=1,
    esm2_dim={1280|384|1664},  # 根据变体不同
    edge_dim=128,               # AF3 pair维度
    hidden_dim=256,
    num_gnn_layers=2,
    dropout=0.3,
    use_scalar_mix=False
)
```

### 训练配置

- **优化器**: AdamW (lr=1e-4, weight_decay=1e-3)
- **损失函数**: MSELoss
- **Early Stopping**: patience=50
- **最大Epoch**: 200
- **评估指标**: Spearman相关系数

---

## 预期结果

### 假设1: with_receptor 应该优于 monomer

**理由**:
- with_receptor 的 AF3 embeddings 包含了 binder-receptor 相互作用信息
- 即使只提取 binder 部分，single/pair embeddings 也携带了复合物的上下文
- 这些上下文信息可能对预测活性有帮助

### 假设2: 节点特征对比

**esm2_only**:
- 预期: 最稳定，性能中上
- 已在 monomer 实验中验证过

**af3_single_only**:
- 预期: 性能较低 (基于monomer实验经验)
- 但with_receptor可能改善

**esm2_af3_combined**:
- 预期: 性能最高或次高
- 但可能过拟合 (1664维 vs 36样本)

### 验证指标

对比 monomer 最佳结果:
- monomer (ESM2 + AF3_pair): Spearman = 0.41~0.47

with_receptor 需达到:
- **≥0.45**: 显著提升 ✓
- **0.40-0.45**: 轻微提升 ±
- **<0.40**: 无提升或下降 ✗

---

## 常见问题

### Q1: 如何中断运行中的实验?

```bash
# 查找进程
ps aux | grep train_with_receptor_5fold.py

# 杀死特定GPU的进程
pkill -f "train_with_receptor_5fold.py --gpu 0"

# 杀死所有相关进程
pkill -f train_with_receptor_5fold.py
```

### Q2: 如何重新运行单个实验?

```bash
# 例如: 重新运行 esm2_only, seed=42, GPU=0
python3 train_with_receptor_5fold.py \
    --variant esm2_only \
    --seed 42 \
    --gpu 0
```

### Q3: 如何查看单个实验的训练日志?

```bash
# 查看实时日志
tail -f logs/with_receptor_parallel/esm2_only_seed42_gpu0.log

# 或查看结果目录的日志
cat results/with_receptor_esm2_only_seed42/training.log
```

### Q4: 数据准备失败怎么办?

检查路径是否正确:
```bash
# ESM2 embeddings
ls NTD_experiment/Candidates_Prediction/candidates_esm2_pt/*.pt | head -5

# with_receptor AF3 embeddings
ls /data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/with_receptor/*.npz | head -5
```

---

## 下一步

实验完成后:

1. **对比 monomer vs with_receptor**
   - 创建对比脚本分析两组实验的差异

2. **如果 with_receptor 更好**:
   - 使用最佳配置预测 10,874 个候选序列
   - 对比预测排名的变化

3. **如果 monomer 更好**:
   - 分析原因 (可能with_receptor引入噪声)
   - 继续使用 monomer 作为最终模型

---

## 文件结构

```
AF3_GNN/
├── prepare_with_receptor_data.py       # 数据准备
├── train_with_receptor_5fold.py        # 训练脚本
├── run_all_with_receptor_experiments.py # 并行启动
├── analyze_with_receptor_results.py    # 结果分析
├── WITH_RECEPTOR_EXPERIMENT.md         # 本文档
│
├── data/
│   ├── with_receptor_esm2_only_topk8.pkl
│   ├── with_receptor_af3_single_only_topk8.pkl
│   └── with_receptor_esm2_af3_combined_topk8.pkl
│
├── results/
│   ├── with_receptor_esm2_only_seed42/
│   │   ├── fold1_best.pth
│   │   ├── ...
│   │   ├── fold5_best.pth
│   │   ├── training.log
│   │   ├── fold_results.csv
│   │   └── summary.pkl
│   ├── ... (8 more experiment dirs)
│   └── with_receptor_analysis/
│       ├── all_results.csv
│       ├── variant_comparison.csv
│       └── seed_comparison.csv
│
└── logs/
    └── with_receptor_parallel/
        ├── esm2_only_seed42_gpu0.log
        ├── ...
        └── esm2_af3_combined_seed456_gpu8.log
```

---

## 联系

有问题请参考:
- 主项目 README: `../README.md`
- Monomer 实验结果: `results/ntdfl_seed42_hybrid_mse85rank15_topk8/`

---

**创建时间**: 2025-11-15
**实验状态**: 准备就绪 ✓
