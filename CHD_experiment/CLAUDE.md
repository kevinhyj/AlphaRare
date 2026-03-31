# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with the CHD_experiment/ subdirectory.

## Project Overview

CHD binder活性预测 — 使用图神经网络(GNN)预测CHD binder蛋白变体的结合活性(sensing folds)。结合Boltz2结构嵌入和ESM2序列嵌入，在20个训练样本上进行小样本学习。

- **训练集**: 20个已知活性的CHD binder变体 (`CHD_binder_sensing_folds.csv`)
- **候选集**: 43,244个待预测的候选序列 (`CHD_interface_mutations_parallel.csv`)
- **评估方法**: 3折或5折交叉验证
- **评估指标**: Spearman相关系数

## Environment Setup

**环境**: `esm_project` (Python 3.9)。注意：`EvolvePro/esm_project.yml` 不存在，需使用以下方式：

```bash
# 方式1: 从根目录的ncaa_env创建
conda env create -f ../../ncaa_env.yml
conda activate ncaa

# 方式2: 从EvolvePro的核心环境扩展
conda env create -f ../../EvolvePro/environment.yml
conda activate evolvepro
pip install fair-esm attrs einops -i https://pypi.org/simple

# 方式3: 从EvolvePro的plm环境
conda env create -f ../../EvolvePro/plm_environment.yml
conda activate plm
pip install fair-esm -i https://pypi.org/simple
```

**关键**: 必须使用官方PyPI源安装fair-esm，清华源会403错误。

## Data Sources

| 数据 | 路径 | 说明 |
|------|------|------|
| 训练样本活性 | `CHD_binder_sensing_folds.csv` | 20个样本，含name/sequence/sensing folds |
| 候选序列 | `CHD_interface_mutations_parallel.csv` | 43,244个变体序列 |
| Boltz2嵌入 | `/data3/CHD_boltz2_embeddings/` | 结构嵌入(single 384D, pair 128D) |
| ESM2嵌入(候选) | `/data3/CHD_candidates_esm2/` | 序列嵌入(43,244个NPZ文件) |
| ESM2嵌入(训练) | `esm2_layer32_per_residue/` | 20个训练样本的ESM2 embeddings |

**注意**: 数据在 `/data3`，代码和结果在 `/data4`（`/data4` 空间不足）。

## Complete Workflow

### Step 1: 提取ESM2嵌入（候选序列）

```bash
# 6个GPU并行提取全部43,244个序列（推荐，约25-30分钟）
conda activate ncaa  # 或 esm_project

for gpu in 0 1 2 3 4 5; do
    python scripts/extract_chd_candidates_esm2.py --gpu $gpu \
        --start_idx $((gpu * 7207)) \
        --end_idx $(((gpu + 1) * 7207)) \
        > /tmp/extract_esm2_gpu${gpu}.log 2>&1 &
done

# 监控
ls /data3/CHD_candidates_esm2/*.npz | wc -l  # 应接近43,244
```

### Step 2: 准备图数据

```bash
# Boltz2 single (384D节点) → data/chd_boltz2_single_topk8.pkl
python scripts/prepare_chd_data.py

# ESM2+Boltz2 combined (1664D节点) → data/chd_esm2_boltz2_combined_topk8.pkl
python scripts/prepare_chd_combined_data.py
```

### Step 3: 训练模型

```bash
# 3折交叉验证（推荐，20个样本用3折）
python scripts/train_chd_3fold.py --data single --seed 456 --gpu 0
python scripts/train_chd_3fold.py --data combined --seed 456 --gpu 0

# 5折交叉验证（Boltz2 only）
python scripts/train_chd_5fold.py --seed 42 --gpu 0

# 多seed并行
for seed in 42 123 456; do
    python scripts/train_chd_3fold.py --data single --seed $seed --gpu $((seed % 8)) &
done
```

**注意**: 3折和5折是**分开的脚本**，不是 `--num_folds` 参数。训练输出到 `results/chd_*_seed{seed}/`，每个fold一个 `fold*_best.pth`。

### Step 4: 预测候选序列

```bash
# 实际使用的预测脚本（基于3-fold ensemble）
python scripts/predict_boltz2_single_seed456.py --gpu 0
python scripts/predict_combined_seed456.py --gpu 0

# 补充缺失样本
python scripts/predict_missing_samples.py

# 合并完整排名
python scripts/merge_complete_ranking.py
```

**已知问题**: `predict_combined_seed456.py` 会跳过约481个缺少Boltz2嵌入的样本。

**注意**: `predict_chd_candidates.py` 尝试加载5-fold模型，但实际只有3-fold模型存在（路径硬编码为 `fold1_best.pth` ~ `fold5_best.pth`），请使用 `predict_boltz2_single_seed456.py` 和 `predict_combined_seed456.py` 代替。

### Step 5: 分析

```bash
# 训练样本排名对比
python scripts/analyze_training_ranking.py

# 提取两个模型top的交集
python scripts/extract_top1000_intersection.py
python scripts/extract_top500_intersection.py
```

## GNN Model Architecture

复用 `../AF3_GNN/optimized_gnn_models.py` 中的 `OptimizedGNN`：

```
节点特征 (N, D) + 边特征 (num_edges, 128)
         ↓
    节点投影: D→256 / 边投影: 128→256
         ↓
    2层 EdgeConditionedGraphConv (hidden=256, dropout=0.3)
    h_i' = W_self*h_i + Σ(α_ij * W_msg * [h_j || e_ij])
         ↓
    Attention Pooling (可学习节点权重)
         ↓
    MLP: 256 → 128 → 64 → 1
         ↓
    输出: sensing folds 预测
```

**超参数**: lr=1e-4, AdamW (weight_decay=1e-3), early_stopping patience=50, max_epochs=200

## Model Configurations & Results

| 配置 | 节点维度 | 边维度 | 性能 (3-fold) |
|------|----------|--------|---------------|
| Boltz2 Single | 384D | 128D | ρ ≈ 0.43 ± 0.38 |
| ESM2 + Boltz2 | 1664D | 128D | ρ ≈ 0.35 ± 0.34 |

**结论**: Boltz2 single 优于 combined，原因：20个样本过少，1664D的combined模型容易过拟合。

## Key Conventions

### 数据格式

```python
# 训练数据CSV: name, sequence, -NTD FL, +NTD FL, sensing folds
# sequence中的*表示突变位点（需要str.replace('*', '').str.len()获取真实长度）

# 图数据 (pickle, 20个样本)
{
    'name': str,
    'node_features': ndarray (seq_len, D),   # D=384或1664
    'edge_index': ndarray (2, num_edges),
    'edge_features': ndarray (num_edges, 128),
    'num_nodes': int,
    'num_edges': int,
    'activity': float
}

# ESM2嵌入 (NPZ)
{'representations': ndarray (seq_len, 1280)}

# Boltz2嵌入 (NPZ)
{'s': ndarray (1, total_len, 384), 'z': ndarray (1, total_len, total_len, 128)}
```

### Binder长度推断

Boltz2嵌入的 total_len = binder_len + 47 (CHD ligand 47残基)
```python
# 从训练数据获取
train_lengths = dict(zip(train_df['name'],
    train_df['sequence'].str.replace('*', '', regex=False).str.len()))

# 候选序列: total_len - 47
binder_length = total_len - 47
```

### Top-K=8 图构建

每个残基i保留：序列邻边(±1, ±2) + pair embedding L2范数Top-8

## Important Notes

1. **环境选择**: 任意包含 fair-esm + torch 的环境均可，推荐 `ncaa`
2. **PyPI源**: fair-esm必须从官方源安装
3. **存储位置**: 数据在 `/data3`，代码/结果在 `/data4`
4. **小样本挑战**: 20个样本导致高方差（Std ±0.3-0.4），3折优于5折
5. **模型复用**: 直接使用 `../AF3_GNN/optimized_gnn_models.py` 的 OptimizedGNN
6. **硬编码路径**: 所有脚本使用绝对路径 `/data4/huangyanjie/NCAA/...`，不可迁移
7. **缺失样本**: 部分训练样本(rank00012, rank00022等)缺少嵌入文件，预测脚本会跳过

## Key Scripts Reference

| 脚本 | 功能 |
|------|------|
| `extract_chd_candidates_esm2.py` | 候选序列ESM2提取（6-GPU并行） |
| `prepare_chd_data.py` | Boltz2 single图数据 |
| `prepare_chd_combined_data.py` | ESM2+Boltz2联合图数据 |
| `train_chd_3fold.py` | 3折训练（主用，--data single/combined） |
| `train_chd_5fold.py` | 5折训练（Boltz2 only） |
| `predict_boltz2_single_seed456.py` | 3-fold集成预测（实际使用的入口） |
| `predict_combined_seed456.py` | combined 3-fold预测 |
| `predict_missing_samples.py` | 补充缺失样本 |
| `merge_complete_ranking.py` | 合并完整排名 |
| `analyze_training_ranking.py` | 训练样本排名分析 |

## Reference

- NTD实验: `../` — 使用AlphaFold3，36个训练样本，ρ ≈ 0.49
- GNN模型: `../AF3_GNN/optimized_gnn_models.py`
