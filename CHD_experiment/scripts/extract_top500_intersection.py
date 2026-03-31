"""
提取Boltz2 single和Combined两个模型预测的top 500样本的交集
输出包含序列信息的CSV文件
"""

import pandas as pd
import numpy as np
from pathlib import Path

# 读取完整预测结果
boltz2_file = Path('../predictions/chd_boltz2_single_seed456_all_predictions_complete.csv')
combined_file = Path('../predictions/chd_combined_seed456_all_predictions_complete.csv')

boltz2_df = pd.read_csv(boltz2_file)
combined_df = pd.read_csv(combined_file)

# 读取候选序列文件
sequences_file = Path('../CHD_interface_mutations_parallel.csv')
sequences_df = pd.read_csv(sequences_file)

print("="*120)
print("提取Top 500样本交集")
print("="*120)

# 获取top 500样本名称
boltz2_top500 = set(boltz2_df.head(500)['name'].tolist())
combined_top500 = set(combined_df.head(500)['name'].tolist())

# 计算交集
intersection = boltz2_top500 & combined_top500

print(f"\nBoltz2 top 500: {len(boltz2_top500)} 样本")
print(f"Combined top 500: {len(combined_top500)} 样本")
print(f"交集: {len(intersection)} 样本")
print(f"交集比例: {len(intersection)/500*100:.1f}%")

# 提取交集样本的详细信息
intersection_list = list(intersection)

# 从两个预测中获取排名信息
boltz2_ranks = boltz2_df[boltz2_df['name'].isin(intersection_list)][['name', 'predicted_sensing_fold', 'rank', 'percentile']].copy()
boltz2_ranks.columns = ['name', 'boltz2_pred', 'boltz2_rank', 'boltz2_percentile']

combined_ranks = combined_df[combined_df['name'].isin(intersection_list)][['name', 'predicted_sensing_fold', 'rank', 'percentile']].copy()
combined_ranks.columns = ['name', 'combined_pred', 'combined_rank', 'combined_percentile']

# 合并两个预测
result = boltz2_ranks.merge(combined_ranks, on='name', how='inner')

# 添加序列信息（列名：mutation_id, mutated_sequence）
sequences_df = sequences_df.rename(columns={'mutation_id': 'name', 'mutated_sequence': 'sequence'})
result = result.merge(sequences_df[['name', 'sequence']], on='name', how='left')

# 按平均预测值排序
result['avg_pred'] = (result['boltz2_pred'] + result['combined_pred']) / 2
result = result.sort_values('avg_pred', ascending=False).reset_index(drop=True)
result['intersection_rank'] = result.index + 1

# 重新排列列顺序
result = result[[
    'intersection_rank', 'name', 'sequence',
    'boltz2_pred', 'boltz2_rank', 'boltz2_percentile',
    'combined_pred', 'combined_rank', 'combined_percentile',
    'avg_pred'
]]

# 保存结果
output_file = Path('../predictions/top500_intersection_seed456.csv')
result.to_csv(output_file, index=False)

print(f"\n✓ 交集样本已保存到: {output_file}")

# 统计分析
print("\n" + "="*120)
print("交集样本统计")
print("="*120)

print(f"\n总样本数: {len(result)}")
print(f"\n平均预测值统计:")
print(f"  - 平均Boltz2预测: {result['boltz2_pred'].mean():.4f}")
print(f"  - 平均Combined预测: {result['combined_pred'].mean():.4f}")
print(f"  - 平均值范围: {result['avg_pred'].min():.4f} ~ {result['avg_pred'].max():.4f}")

print(f"\n排名分布:")
print(f"  - Boltz2排名范围: {result['boltz2_rank'].min()} ~ {result['boltz2_rank'].max()}")
print(f"  - Combined排名范围: {result['combined_rank'].min()} ~ {result['combined_rank'].max()}")

# Top 10交集样本
print("\n" + "="*120)
print("Top 10交集样本（按平均预测值排序）")
print("="*120)
print(f"{'排名':<6} {'样本名称':<45} {'平均预测':<12} {'Boltz2排名':<12} {'Combined排名':<12}")
print("="*120)

for idx, row in result.head(10).iterrows():
    print(f"{row['intersection_rank']:<6} {row['name'][:43]:<45} {row['avg_pred']:<12.4f} {int(row['boltz2_rank']):<12} {int(row['combined_rank']):<12}")

print("="*120)

# 检查训练样本是否在交集中
train_df = pd.read_csv('../CHD_binder_sensing_folds.csv')
train_names = set(train_df['name'].tolist())

train_in_intersection = intersection & train_names
print(f"\n训练样本在交集中: {len(train_in_intersection)}/{len(train_names)}")

if train_in_intersection:
    print("\n交集中的训练样本:")
    train_intersection = result[result['name'].isin(train_in_intersection)].merge(
        train_df[['name', 'sensing folds']], on='name', how='left'
    ).sort_values('sensing folds', ascending=False)

    for _, row in train_intersection.iterrows():
        print(f"  - {row['name'][:45]} (活性={row['sensing folds']:.2f}, 交集排名={int(row['intersection_rank'])})")

print("\n" + "="*120)
print("完成!")
print("="*120)
