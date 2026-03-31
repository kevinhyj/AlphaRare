# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NTD蛋白活性预测实验 - 使用深度学习方法预测NTD蛋白变体的活性（sensing_fold）。结合ESM2序列信息和AF3结构信息，在36个样本上进行小样本学习。

- **训练集**: 36个已知活性的NTD蛋白变体 (`NTD_activity.csv`)
- **候选集**: 10,874个待预测的候选序列 (`Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv`)
- **评估方法**: 5折交叉验证
- **评估指标**: Spearman相关系数

## Sub-directory Roles

| 目录 | 职责 |
|------|------|
| `Systematic_Experiments/` | **Phase 1 baseline**: 6种特征类型 × 2种模型(NN/RF)的系统性消融实验，确定最优特征组合 |
| `ESM2_Sequence_Models/` | **Phase 2 baseline**: BiGRU + TCN序列模型，作为GNN的对比基线 |
| `ESM2_only/` | 存储训练样本的ESM2多层嵌入（layers 25-32），供ScalarMix实验使用 |
| `AF3_GNN/` | **Phase 3-6 主实验**: 图神经网络，最终最优模型所在 |
| `Candidates_Prediction/` | 对10,874个候选序列进行集成预测和排名 |
| `CHD_experiment/` | 迁移学习子实验，将NTD的GNN方法应用于CHD蛋白（20个训练样本，43,244个候选） |
| `best_models/` | 保存最终用于候选预测的模型checkpoint |
| `_backup_scripts/` | 历史脚本存档，仅供参考，不再维护 |

## Experiment Evolution (实验演进路径)

```
Phase 1: Systematic_Experiments/
  6 feature types × 2 models → 确定ESM2 + NN最优
         ↓
Phase 2: ESM2_Sequence_Models/
  BiGRU + TCN → 序列模型基线 (~0.35 Spearman)
         ↓
Phase 3: AF3_GNN/ (gnn_models.py)
  AF3 dense GNN → 0.380 ± 0.315
         ↓
Phase 4: AF3_GNN/ (optimized_gnn_models.py)
  ESM2 nodes + Top-K=8 sparse → 0.490 ± 0.084  ← 训练最优
         ↓
Phase 5: AF3_GNN/ (with_receptor variants)
  With-Receptor pair edges → 0.510 ± 0.163  ← 候选预测最优
         ↓
Phase 6: Candidates_Prediction/
  5-fold ensemble → 10,874候选序列排名
```

## Model Architecture

### Input Features
| Feature | Dim | Source | Usage |
|---------|-----|--------|-------|
| ESM2 Single | 1280 | ESM2 layer 32 | 节点特征 (主要) |
| AF3 Single | 384 | AlphaFold3 | 节点特征 (备选) |
| AF3 Pair | 128 | AlphaFold3 monomer/complex | 边特征 |
| AF3 Pair (Complex) | 128 | AlphaFold3 with_receptor | 边特征 (推荐) |

### Core GNN Architecture (OptimizedGNN)
```
节点特征 (N, 1280) + 边特征 (N, N, 128)
         ↓
    节点投影: 1280 → 256 / 边投影: 128 → 256
         ↓
    2层 EdgeConditionedGraphConv (hidden=256, dropout=0.3)
    h_i' = W_self*h_i + Σ(α_ij * W_msg * [h_j || e_ij])
    α_ij = softmax(MLP([h_i, h_j, e_ij]))
         ↓
    Attention Pooling (可学习节点权重)
    graph_emb = Σ(attn_weight_i × node_i)
         ↓
    MLP: [256 → 128 → 64 → 1]
         ↓
    输出: 活性预测 (scalar)
```

### Experimental Evolution Results

| Stage | Config | Mean Rho | Notes |
|-------|--------|----------|-------|
| 1. AF3 GNN (dense) | AF3 Single + AF3 Pair | 0.380 ± 0.315 | 5 seeds, `gnn_models.py` |
| 2. ESM2 GNN | ESM2 + AF3 Pair | 0.413 ± 0.261 | +8.7% vs AF3 |
| 3. Top-K=8 | ESM2 + Top8 edges | **0.490 ± 0.084** | `optimized_gnn_models.py` |
| 4. Scalar Mix | ESM2(layers25-32) + Top8 | 0.498 ± 0.092 | +1.6%, 弃用(计算量大) |
| 5. Hybrid Loss | MSE + Ranking | 0.419 | -38.7%, 弃用 |
| 6. With-Receptor | ESM2 + with_receptor pair | **0.510 ± 0.163** | 候选预测最优 |
| 7. Hybrid Pair | Monomer + Complex pair | 0.497 | 参数量增加, 弃用 |

## Best Configuration (Final)

**推荐配置**: ESM2 + Top-K=8 + With-Receptor Pair
- **节点**: ESM2 layer 32 (1280D)
- **边**: AF3 pair embedding (with_receptor, 128D)
- **图**: Top-K=8稀疏图 (~1000边/样本)
- **性能**: ~0.49 Spearman (8 seeds)
- **模型文件**: `best_models/esm2_af3_combined_with_receptor_seed42/`

## Key Optimizations

### Top-K Sparse Graph
```python
# 对每个残基i, 选择Top-K最重要邻居
importance = ||pair_emb[i,j]||_2  # 边重要性 = pair_emb的L2范数
# 保留Top-K最重要边 + 序列邻边(i±1, i±2)
```
- K=8: 0.490 ± 0.084 (最佳)
- K=12: 0.461 ± 0.123
- K=16: 0.447 ± 0.080

### With-Receptor vs Monomer
- **Monomer**: AlphaFold3输入仅binder序列
- **With-Receptor**: AlphaFold3输入binder + ligand (NTD receptor)
- **结论**: With-Receptor pair在候选预测中富集度更高

### Discarded Approaches
```python
# Hybrid Loss (MSE + Ranking) - 效果下降, 弃用
loss = 0.85 * MSE + 0.15 * Ranking  # 0.6833 → 0.4191 (-38.7%)

# ScalarMix - 性能提升有限, 弃用
weights = softmax(learnable_weights)  # (8,) for layers 25-32
# +1.6% 提升 vs 4× 计算量
```

## Common Commands

### 图神经网络训练
```bash
cd AF3_GNN

# 推荐: 多种子评估
python multi_seed_evaluation.py --config single_layer_topk8 --num_seeds 8

# 5折CV训练
python train_optimized_gnn.py               # Top-K + Scalar Mix实验
python train_with_receptor_5fold.py         # With-Receptor训练
python train_ntdfl_8seeds.py                # NTDFL 8种子训练
```

### 候选序列预测
```bash
cd Candidates_Prediction
python predict_with_5fold_ensemble.py       # 推荐: 5折集成预测
python predict_with_5fold_ensemble_v2_config3.py
```

### 数据准备
```bash
cd AF3_GNN
python prepare_topk_graph_data.py           # Top-K稀疏图
python prepare_with_receptor_data.py        # With-Receptor数据
python extract_esm2_layers.py               # ESM2多层embeddings

cd ../Systematic_Experiments
python prepare_all_features.py              # 准备6种特征文件
python run_all_experiments.py               # 运行12种实验组合
```

### 分析与可视化
```bash
cd AF3_GNN
python analyze_optimization_results.py
python analyze_with_receptor_results.py
python summarize_top4_results.py
```

## Data Structure

### 图数据格式 (pickle)
```python
{
    'node_features': ndarray,  # (seq_len, 1280) 或 (seq_len, 8, 1280)
    'edge_features': ndarray,  # (seq_len, seq_len, 128) 或 (num_edges, 128)
    'edge_index': ndarray,     # (2, num_edges) 稀疏图; None 表示完整图
    'num_edges': int,
    'sparsity': float,
    'label': float,            # 活性值 (sensing_fold)
    'name': str
}
```

### 特征维度
| Config | Node Dim | Edge Dim |
|--------|----------|----------|
| ESM2 only | 1280 | 128 |
| ESM2 + AF3 | 1664 | 128 |
| AF3 only | 384 | 128 |

### 数据路径
```python
esm2_dir    = 'Candidates_Prediction/candidates_esm2_pt'       # .pt files
af3_monomer = '/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer'
af3_complex = '/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/with_receptor'
data_dir    = 'AF3_GNN/data/'                                  # .pkl graph files
```

### 图数据文件 (AF3_GNN/data/)
```
single_layer_topk8_graph.pkl          (37 MB)  - 单层ESM2 + Top8  ← 主要使用
single_layer_topk{12,16,24}_graph.pkl          - 消融实验
single_layer_full_graph.pkl           (168 MB) - 完整图(对比)
multilayer_topk8_graph.pkl            (154 MB) - ScalarMix实验(弃用)
with_receptor_esm2_only_topk8.pkl     (37 MB)  - With-Receptor + ESM2  ← 候选预测使用
with_receptor_af3_single_only_topk8.pkl (25 MB)
with_receptor_esm2_af3_combined_topk8.pkl (42 MB)
hybrid_pair_*.pkl                              - Hybrid Pair实验(弃用)
```

## Conventions

### 随机种子
```python
seeds = [42, 123, 456, 789, 2023, 2024, 2025, 3407, 9527, 10086]
```

### 模型保存
- 格式: `fold{fold_idx}_best.pth`，5折交叉验证，早停patience=30
- 路径: `AF3_GNN/results/{config}_{seed}/`

### 实验命名
```
{config}_{seed}/   例: seed42_single_layer_topk8/
ntdfl_{seed}_{loss}_{graph}/  例: ntdfl_seed42_hybrid_mse85rank15_topk8/
```

## CHD_experiment (迁移子实验)

将NTD的GNN方法迁移到CHD蛋白，直接复用 `AF3_GNN/optimized_gnn_models.py` 中的 `OptimizedGNN`。

- **训练集**: 20个CHD binder变体（更小样本）
- **候选集**: 43,244个候选序列
- **结构嵌入**: Boltz2（替代AF3），single 384D + pair 128D
- **数据存储**: `/data3/`（`/data4`空间不足）
- **环境**: `esm_project`（`conda activate esm_project`）
- **性能**: Boltz2 single ρ ≈ 0.43 ± 0.38（3折）
- 详见 `CHD_experiment/CLAUDE.md`

## Enrichment Analysis (候选预测富集度)

使用With-Receptor pair embedding:
| Top N | 全体富集率 | 高活性(>3.0)富集率 |
|-------|-----------|------------------|
| Top 500 | 3.62x | 10.87x ⭐⭐ |
| Top 1000 | 2.11x | 7.25x ⭐ |
| Top 2000 | 1.66x | 4.53x |

## Key Files

| File | Purpose |
|------|---------|
| `AF3_GNN/optimized_gnn_models.py` | OptimizedGNN, ScalarMix, EdgeConditionedGraphConv(稀疏) |
| `AF3_GNN/gnn_models.py` | AF3_GNN, EdgeConditionedGraphConv(密集，早期版本) |
| `AF3_GNN/ranking_losses.py` | PairwiseRankingLoss, ListwiseRankingLoss, HybridLoss |
| `AF3_GNN/train_optimized_gnn.py` | 5-fold CV训练，Top-K + ScalarMix支持 |
| `AF3_GNN/multi_seed_evaluation.py` | 多种子评测框架（推荐入口） |
| `AF3_GNN/train_with_receptor_5fold.py` | With-Receptor 5折训练 |
| `AF3_GNN/train_ntdfl_8seeds.py` | NTDFL 8种子训练 |
| `Candidates_Prediction/predict_with_5fold_ensemble.py` | 候选序列集成预测（推荐入口） |
| `Systematic_Experiments/prepare_all_features.py` | 准备6种特征文件 |
| `Systematic_Experiments/run_all_experiments.py` | 12种实验组合系统评估 |
| `ESM2_Sequence_Models/models.py` | BiGRU + TCN序列模型 |

## Important Documentation

| File | Description |
|------|-------------|
| `AF3_GNN/MODEL_EVOLUTION_SUMMARY.md` | 模型演进总结 |
| `AF3_GNN/MODEL_OPTIMIZATION_JOURNEY.md` | 模型优化历程 |
| `AF3_GNN/PREDICTION_RESULTS_SUMMARY.md` | 预测结果总结 |
| `AF3_GNN/EXPERIMENT_LOG.md` | 完整实验日志 |
| `AF3_GNN/WITH_RECEPTOR_RESULTS_SUMMARY.md` | With-Receptor结果总结 |
| `README.md` | 详细技术文档 (47KB) |
