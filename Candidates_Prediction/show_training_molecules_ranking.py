#!/usr/bin/env python3
"""显示36个训练分子在10874个候选分子中的排名和分位数"""

import pandas as pd
import numpy as np

# 读取真实活性值
graph_info = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/graph_info.csv')
graph_info['name_normalized'] = graph_info['name'].str.upper().str.replace('_', '')

# 读取预测排名
rankings = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/training_molecules_rankings.csv')
rankings['name_normalized'] = rankings['Name'].str.upper().str.replace('_', '')

# 合并数据
merged = pd.merge(
    rankings,
    graph_info[['name_normalized', 'label']],
    on='name_normalized',
    how='left'
)

# 重命名列
merged = merged.rename(columns={
    'Name': '分子名称',
    'label': '真实活性值',
    'Predicted_sensing_fold': '预测活性值',
    'Rank': '排名'
})

# 计算分位数 (排名/总数)
total_candidates = 10874
merged['分位数(%)'] = (merged['排名'] / total_candidates * 100).round(2)

# 按真实活性值从大到小排序
merged_sorted = merged.sort_values('真实活性值', ascending=False)

# 选择要显示的列
result = merged_sorted[[
    '分子名称',
    '真实活性值',
    '预测活性值',
    '排名',
    '分位数(%)',
    'Rank_Category'
]]

# 显示结果
print("=" * 120)
print("36个训练分子在10874个候选分子中的排名情况（按真实活性值从大到小排序）")
print("=" * 120)
print()

# 设置pandas显示选项
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
pd.set_option('display.float_format', lambda x: f'{x:.4f}' if abs(x) < 100 else f'{x:.2f}')

print(result.to_string(index=False))
print()

# 统计信息
print("=" * 120)
print("统计信息:")
print("=" * 120)
print(f"总候选分子数: {total_candidates:,}")
print(f"训练分子数: {len(merged)}")
print()

# 按排名区间统计
top500 = len(merged[merged['排名'] <= 500])
top1000 = len(merged[merged['排名'] <= 1000])
top5000 = len(merged[merged['排名'] <= 5000])

print(f"排名分布:")
print(f"  Top 500 (前5%):   {top500:2d} 个 ({top500/len(merged)*100:.1f}%)")
print(f"  Top 1000 (前10%): {top1000:2d} 个 ({top1000/len(merged)*100:.1f}%)")
print(f"  Top 5000 (前46%): {top5000:2d} 个 ({top5000/len(merged)*100:.1f}%)")
print(f"  其他:            {len(merged)-top5000:2d} 个 ({(len(merged)-top5000)/len(merged)*100:.1f}%)")
print()

# 活性值统计
print(f"真实活性值统计:")
print(f"  最大值: {merged['真实活性值'].max():.4f}")
print(f"  最小值: {merged['真实活性值'].min():.4f}")
print(f"  平均值: {merged['真实活性值'].mean():.4f}")
print(f"  中位数: {merged['真实活性值'].median():.4f}")
print()

# 高活性分子(>3.0)排名情况
high_activity = merged[merged['真实活性值'] > 3.0].sort_values('真实活性值', ascending=False)
if len(high_activity) > 0:
    print(f"高活性分子(>3.0)排名情况 ({len(high_activity)}个):")
    for _, row in high_activity.iterrows():
        print(f"  {row['分子名称']:40s} 活性={row['真实活性值']:6.4f} 排名={row['排名']:5d} (前{row['分位数(%)']:5.2f}%)")

print()
print("=" * 120)
