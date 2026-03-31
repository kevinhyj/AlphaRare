# 备份脚本说明

本目录包含已完成使用或被新版本替代的脚本，保留作为参考。

## 备份时间
2025-11-13

## 文件分类

### 调试和检查脚本
- `check_npz_contents.py` - 检查npz文件内容
- `check_candidate_data.py` - 检查候选数据
- `check_npz_for_sequence.py` - 检查特定序列的npz文件
- `check_training_progress.py` - 检查训练进度
- `debug_embeddings.py` - 调试embedding维度问题（已解决）

### 数据提取和准备（已完成）
- `extract_pair_embeddings.py` - 早期的pair embedding提取脚本
- `extract_candidates_esm2.py` - 10874个候选序列的ESM2提取（已完成）
- `prepare_graph_data.py` - 早期图数据准备（被prepare_topk_graph_data.py替代）
- `prepare_multimodal_data.py` - 多模态数据准备（被新版本替代）

### 旧版训练脚本
- `train_baseline_fixed.py` - 旧的baseline训练脚本
- `train_gnn.py` - 早期GNN训练脚本
- `train_multimodal_gnn.py` - 单折多模态训练
- `train_multimodal_multiseeds.py` - 多模态多种子训练
- `train_multi_seeds.py` - 旧的多种子训练脚本

### 旧版预测脚本
- `predict_candidates.py` - 使用旧AF3 MLP模型预测
- `predict_with_gnn.py` - 早期GNN预测脚本（被predict_gnn_candidates.py替代）

### 探索性实验（已完成）
- `few_shot_training.py` - Few-shot学习实验
- `pooling_methods.py` - 池化方法对比实验
- `transformer_models.py` - Transformer架构探索（未使用）

### 分析脚本
- `analyze_known_rankings.py` - 早期排名分析（被analyze_training_rankings.py替代）
- `compare_with_baselines.py` - 与基线模型对比

## 当前使用的核心脚本

### AF3_GNN/
- `gnn_models.py` - GNN模型定义
- `optimized_gnn_models.py` - 优化后的模型定义
- `prepare_topk_graph_data.py` - Top-K图数据准备
- `prepare_all_graph_variants.py` - 所有图变体准备
- `train_optimized_gnn.py` - 优化后的训练脚本
- `train_multilayer_topk8_single_seed.py` - 多层ESM2训练
- `multi_seed_evaluation.py` - 多种子评估
- `multi_seed_evaluation_parallel.py` - 并行多种子评估
- `run_single_seed.py` - 单种子训练
- `summarize_top4_results.py` - 结果总结
- `analyze_optimization_results.py` - 优化结果分析
- `calculate_multilayer_stats.py` - 多层ESM2统计
- `extract_esm2_layers.py` - 提取多层ESM2特征
- `extract_multimodal_stats.py` - 多模态统计提取

### Candidates_Prediction/
- `predict_gnn_candidates.py` - 最终使用的GNN预测脚本
- `analyze_training_rankings.py` - 分析36个训练分子的排名
- `convert_to_fasta.py` - CSV转FASTA格式

## 恢复方法
如需恢复任何脚本，可以直接从本目录复制回原位置。

## 清理原因
这些脚本已完成其使命：
1. 调试脚本：问题已解决，不再需要
2. 数据准备：数据已提取完成
3. 旧版本：已被新的优化版本替代
4. 探索性实验：实验已完成，结论已记录在报告中

保留这些文件作为参考，以便将来查看实验历史。
