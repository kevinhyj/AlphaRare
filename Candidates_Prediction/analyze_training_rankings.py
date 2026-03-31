"""
分析36个训练分子在10874个候选序列中的排名

计算富集因子:
- Top 100, Top 500, Top 1000中包含多少个已知活性分子
- 计算enrichment factor = (实际命中数 / 理论随机命中数)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# 读取数据
training_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/ESM2_only/NTD_sequences.csv')
predictions_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/gnn_predictions_10874.csv')

# 读取36个训练分子的名称
training_df = pd.read_csv(training_csv)
training_names = set(training_df['Name'].str.lower())  # 转小写以便匹配
print(f"读取到 {len(training_names)} 个训练分子")

# 读取预测结果
predictions_df = pd.read_csv(predictions_csv)
print(f"读取到 {len(predictions_df)} 个预测结果")

# 标记哪些是训练分子
predictions_df['is_training'] = predictions_df['Name'].str.lower().isin(training_names)

# 统计有多少个训练分子在预测结果中
n_training_in_predictions = predictions_df['is_training'].sum()
print(f"\n在预测结果中找到 {n_training_in_predictions}/{len(training_names)} 个训练分子")

# 获取训练分子的排名信息
training_rankings = predictions_df[predictions_df['is_training']].copy()
training_rankings = training_rankings.sort_values('Rank')

print("\n" + "="*80)
print("36个训练分子在10874个候选序列中的排名:")
print("="*80)
print(training_rankings[['Rank', 'Name', 'Predicted_sensing_fold']].to_string(index=False))

# 计算富集因子
total_candidates = len(predictions_df)
total_training = n_training_in_predictions

def calculate_enrichment(top_n):
    """计算Top N的富集因子"""
    hits_in_top_n = (training_rankings['Rank'] <= top_n).sum()
    expected_random = (top_n / total_candidates) * total_training
    enrichment = hits_in_top_n / expected_random if expected_random > 0 else 0
    return hits_in_top_n, expected_random, enrichment

print("\n" + "="*80)
print("富集分析:")
print("="*80)

for top_n in [100, 500, 1000]:
    hits, expected, enrichment = calculate_enrichment(top_n)
    print(f"\nTop {top_n}:")
    print(f"  实际命中: {hits}/{total_training} ({hits/total_training*100:.1f}%)")
    print(f"  期望命中 (随机): {expected:.2f} ({expected/total_training*100:.1f}%)")
    print(f"  富集因子: {enrichment:.2f}x")

# 统计排名分布
print("\n" + "="*80)
print("排名分布统计:")
print("="*80)
print(f"  最高排名: {training_rankings['Rank'].min()}")
print(f"  最低排名: {training_rankings['Rank'].max()}")
print(f"  平均排名: {training_rankings['Rank'].mean():.1f}")
print(f"  中位数排名: {training_rankings['Rank'].median():.1f}")

# 按排名分段统计
bins = [0, 100, 500, 1000, 5000, total_candidates]
labels = ['Top 100', 'Top 500', 'Top 1000', 'Top 5000', 'Others']
training_rankings['Rank_Category'] = pd.cut(training_rankings['Rank'], bins=bins, labels=labels)

print("\n排名分段分布:")
for category in labels:
    count = (training_rankings['Rank_Category'] == category).sum()
    print(f"  {category}: {count} ({count/total_training*100:.1f}%)")

# 保存详细结果
output_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/training_molecules_rankings.csv')
training_rankings.to_csv(output_file, index=False)
print(f"\n详细排名结果已保存: {output_file}")

# 显示预测值分布
print("\n" + "="*80)
print("预测值统计:")
print("="*80)
print(f"训练分子:")
print(f"  预测值范围: [{training_rankings['Predicted_sensing_fold'].min():.4f}, {training_rankings['Predicted_sensing_fold'].max():.4f}]")
print(f"  平均预测值: {training_rankings['Predicted_sensing_fold'].mean():.4f}")
print(f"  中位数预测值: {training_rankings['Predicted_sensing_fold'].median():.4f}")

print(f"\n所有候选序列:")
print(f"  预测值范围: [{predictions_df['Predicted_sensing_fold'].min():.4f}, {predictions_df['Predicted_sensing_fold'].max():.4f}]")
print(f"  平均预测值: {predictions_df['Predicted_sensing_fold'].mean():.4f}")
print(f"  中位数预测值: {predictions_df['Predicted_sensing_fold'].median():.4f}")

print("\n" + "="*80)
