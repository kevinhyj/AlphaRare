"""
分析训练样本在候选序列中的排名
按真实活性从大到小排序，对比Boltz2 single和ESM2+Boltz2 combined两种方法
"""

import pandas as pd
import numpy as np
from pathlib import Path

# 读取两种方法的排名结果
boltz2_file = Path('../predictions/chd_boltz2_single_seed456_training_ranking.csv')
combined_file = Path('../predictions/chd_combined_seed456_training_ranking.csv')

boltz2_df = pd.read_csv(boltz2_file)
combined_df = pd.read_csv(combined_file)

# 合并数据
merged = boltz2_df[['name', 'sensing folds', 'rank', 'percentile']].merge(
    combined_df[['name', 'rank', 'percentile']],
    on='name',
    how='outer',
    suffixes=('_boltz2', '_combined')
)

# 按真实活性从大到小排序
merged = merged.sort_values('sensing folds', ascending=False).reset_index(drop=True)

# 添加活性排名
merged['activity_rank'] = range(1, len(merged) + 1)

# 计算统计
print("="*120)
print("CHD 训练样本在候选序列中的排名分析 (Seed 456)")
print("="*120)
print(f"\n总样本数: {len(merged)}")
print(f"  - Boltz2 single 覆盖: {boltz2_df.shape[0]} 样本")
print(f"  - ESM2+Boltz2 combined 覆盖: {combined_df.shape[0]} 样本")

# 候选集总数
boltz2_total = 42229
combined_total = 43225

print(f"\n候选序列总数:")
print(f"  - Boltz2 single: {boltz2_total:,}")
print(f"  - Combined: {combined_total:,}")

print("\n" + "="*120)
print(f"{'活性':<6} {'样本名称':<45} {'真实活性':<12} {'Boltz2排名':<15} {'Boltz2百分位':<15} {'Combined排名':<15} {'Combined百分位':<15}")
print(f"{'排名':<6} {'':<45} {'Sensing Folds':<12} {'(绝对/总数)':<15} {'(%)':<15} {'(绝对/总数)':<15} {'(%)':<15}")
print("="*120)

for idx, row in merged.iterrows():
    act_rank = row['activity_rank']
    name = row['name'][:43]
    activity = row['sensing folds']

    # Boltz2排名
    if pd.notna(row['rank_boltz2']):
        b_rank = int(row['rank_boltz2'])
        b_pct = row['percentile_boltz2']
        b_rank_str = f"{b_rank:,}/{boltz2_total:,}"
        b_pct_str = f"{b_pct:.2f}%"

        # 标记
        if b_pct < 10:
            b_pct_str += " ✓✓"
        elif b_pct < 30:
            b_pct_str += " ✓"
        elif b_pct > 80:
            b_pct_str += " ✗"
    else:
        b_rank_str = "N/A"
        b_pct_str = "N/A"

    # Combined排名
    if pd.notna(row['rank_combined']):
        c_rank = int(row['rank_combined'])
        c_pct = row['percentile_combined']
        c_rank_str = f"{c_rank:,}/{combined_total:,}"
        c_pct_str = f"{c_pct:.2f}%"

        if c_pct < 10:
            c_pct_str += " ✓✓"
        elif c_pct < 30:
            c_pct_str += " ✓"
        elif c_pct > 80:
            c_pct_str += " ✗"
    else:
        c_rank_str = "N/A"
        c_pct_str = "N/A"

    print(f"{act_rank:<6} {name:<45} {activity:<12.4f} {b_rank_str:<15} {b_pct_str:<15} {c_rank_str:<15} {c_pct_str:<15}")

print("="*120)

# 统计分析
print("\n高活性样本筛选能力分析 (Top 30%百分位):")
print("-"*120)

# 定义高活性阈值（活性值 > 1.5）
high_activity_mask = merged['sensing folds'] > 1.5
high_activity_samples = merged[high_activity_mask]

print(f"\n高活性样本 (活性 > 1.5): {len(high_activity_samples)} / {len(merged)}")

if len(high_activity_samples) > 0:
    # Boltz2 single
    boltz2_high = high_activity_samples[high_activity_samples['percentile_boltz2'].notna()]
    if len(boltz2_high) > 0:
        boltz2_top30 = (boltz2_high['percentile_boltz2'] < 30).sum()
        boltz2_top10 = (boltz2_high['percentile_boltz2'] < 10).sum()
        print(f"\nBoltz2 Single:")
        print(f"  - Top 10%捕获: {boltz2_top10}/{len(boltz2_high)} ({boltz2_top10/len(boltz2_high)*100:.1f}%)")
        print(f"  - Top 30%捕获: {boltz2_top30}/{len(boltz2_high)} ({boltz2_top30/len(boltz2_high)*100:.1f}%)")
        print(f"  - 平均百分位: {boltz2_high['percentile_boltz2'].mean():.2f}%")

    # Combined
    combined_high = high_activity_samples[high_activity_samples['percentile_combined'].notna()]
    if len(combined_high) > 0:
        combined_top30 = (combined_high['percentile_combined'] < 30).sum()
        combined_top10 = (combined_high['percentile_combined'] < 10).sum()
        print(f"\nESM2+Boltz2 Combined:")
        print(f"  - Top 10%捕获: {combined_top10}/{len(combined_high)} ({combined_top10/len(combined_high)*100:.1f}%)")
        print(f"  - Top 30%捕获: {combined_top30}/{len(combined_high)} ({combined_top30/len(combined_high)*100:.1f}%)")
        print(f"  - 平均百分位: {combined_high['percentile_combined'].mean():.2f}%")

# 整体统计
print("\n" + "-"*120)
print("全部训练样本统计:")

boltz2_valid = merged[merged['percentile_boltz2'].notna()]
combined_valid = merged[merged['percentile_combined'].notna()]

if len(boltz2_valid) > 0:
    print(f"\nBoltz2 Single ({len(boltz2_valid)} 样本):")
    print(f"  - 平均百分位: {boltz2_valid['percentile_boltz2'].mean():.2f}%")
    print(f"  - 中位百分位: {boltz2_valid['percentile_boltz2'].median():.2f}%")
    print(f"  - Top 30%样本数: {(boltz2_valid['percentile_boltz2'] < 30).sum()}")
    print(f"  - Top 50%样本数: {(boltz2_valid['percentile_boltz2'] < 50).sum()}")

if len(combined_valid) > 0:
    print(f"\nESM2+Boltz2 Combined ({len(combined_valid)} 样本):")
    print(f"  - 平均百分位: {combined_valid['percentile_combined'].mean():.2f}%")
    print(f"  - 中位百分位: {combined_valid['percentile_combined'].median():.2f}%")
    print(f"  - Top 30%样本数: {(combined_valid['percentile_combined'] < 30).sum()}")
    print(f"  - Top 50%样本数: {(combined_valid['percentile_combined'] < 50).sum()}")

print("\n" + "="*120)
print("分析完成!")
print("="*120)

# 保存详细结果
output_file = Path('../predictions/training_ranking_comparison_seed456.csv')
merged.to_csv(output_file, index=False)
print(f"\n✓ 详细结果已保存到: {output_file}")
