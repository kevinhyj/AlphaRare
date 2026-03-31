"""
合并缺失样本预测，生成完整的训练样本排名表
"""

import pandas as pd
import numpy as np
from pathlib import Path

# 读取原始预测结果
boltz2_all = pd.read_csv('../predictions/chd_boltz2_single_seed456_all_predictions.csv')
combined_all = pd.read_csv('../predictions/chd_combined_seed456_all_predictions.csv')

# 读取补充预测
boltz2_missing = pd.read_csv('../predictions/missing_boltz2_single_seed456.csv')
combined_missing = pd.read_csv('../predictions/missing_combined_seed456.csv')

# 添加is_training标记
boltz2_missing['is_training'] = True
combined_missing['is_training'] = True

# 合并到完整预测中
boltz2_complete = pd.concat([boltz2_all, boltz2_missing], ignore_index=True)
combined_complete = pd.concat([combined_all, combined_missing], ignore_index=True)

# 重新排序和计算排名
boltz2_complete = boltz2_complete.sort_values('predicted_sensing_fold', ascending=False).reset_index(drop=True)
boltz2_complete['rank'] = boltz2_complete.index + 1
boltz2_complete['percentile'] = (boltz2_complete['rank'] / len(boltz2_complete) * 100).round(2)

combined_complete = combined_complete.sort_values('predicted_sensing_fold', ascending=False).reset_index(drop=True)
combined_complete['rank'] = combined_complete.index + 1
combined_complete['percentile'] = (combined_complete['rank'] / len(combined_complete) * 100).round(2)

# 保存完整预测
boltz2_complete.to_csv('../predictions/chd_boltz2_single_seed456_all_predictions_complete.csv', index=False)
combined_complete.to_csv('../predictions/chd_combined_seed456_all_predictions_complete.csv', index=False)

print(f"✓ Boltz2 complete: {len(boltz2_complete)} 样本")
print(f"✓ Combined complete: {len(combined_complete)} 样本")

# 提取训练样本排名
train_df = pd.read_csv('../CHD_binder_sensing_folds.csv')

boltz2_training = boltz2_complete[boltz2_complete['is_training']].copy()
boltz2_training = boltz2_training.merge(
    train_df[['name', 'sensing folds']], on='name', how='left'
)

combined_training = combined_complete[combined_complete['is_training']].copy()
combined_training = combined_training.merge(
    train_df[['name', 'sensing folds']], on='name', how='left'
)

# 保存训练样本排名
boltz2_training.to_csv('../predictions/chd_boltz2_single_seed456_training_ranking_complete.csv', index=False)
combined_training.to_csv('../predictions/chd_combined_seed456_training_ranking_complete.csv', index=False)

print(f"✓ Boltz2 training samples: {len(boltz2_training)}")
print(f"✓ Combined training samples: {len(combined_training)}")

# 生成完整的对比表
merged = boltz2_training[['name', 'sensing folds', 'rank', 'percentile', 'predicted_sensing_fold']].merge(
    combined_training[['name', 'rank', 'percentile', 'predicted_sensing_fold']],
    on='name',
    how='outer',
    suffixes=('_boltz2', '_combined')
)

# 按真实活性从大到小排序
merged = merged.sort_values('sensing folds', ascending=False).reset_index(drop=True)
merged['activity_rank'] = range(1, len(merged) + 1)

# 保存
merged.to_csv('../predictions/training_ranking_comparison_seed456_complete.csv', index=False)

print(f"\n✓ 完整对比表已保存: training_ranking_comparison_seed456_complete.csv")
print(f"  总样本数: {len(merged)}")

# 打印摘要
print("\n" + "="*120)
print("完整训练样本排名对比")
print("="*120)
print(f"{'活性排名':<8} {'样本名称':<45} {'真实活性':<12} {'Boltz2百分位':<15} {'Combined百分位':<15}")
print("="*120)

for idx, row in merged.iterrows():
    name = row['name'][:43]
    activity = row['sensing folds']

    b_pct = row['percentile_boltz2'] if pd.notna(row['percentile_boltz2']) else np.nan
    c_pct = row['percentile_combined'] if pd.notna(row['percentile_combined']) else np.nan

    b_str = f"{b_pct:.2f}%" if pd.notna(b_pct) else "N/A"
    c_str = f"{c_pct:.2f}%" if pd.notna(c_pct) else "N/A"

    # 标记
    if pd.notna(b_pct):
        if b_pct < 10:
            b_str += " ✓✓"
        elif b_pct < 30:
            b_str += " ✓"
        elif b_pct > 80:
            b_str += " ✗"

    if pd.notna(c_pct):
        if c_pct < 10:
            c_str += " ✓✓"
        elif c_pct < 30:
            c_str += " ✓"
        elif c_pct > 80:
            c_str += " ✗"

    print(f"{idx+1:<8} {name:<45} {activity:<12.4f} {b_str:<15} {c_str:<15}")

print("="*120)

# 统计
print("\n高活性样本 (活性 > 1.5) 捕获率:")
high_mask = merged['sensing folds'] > 1.5
high_samples = merged[high_mask]

if len(high_samples) > 0:
    boltz2_high = high_samples[high_samples['percentile_boltz2'].notna()]
    combined_high = high_samples[high_samples['percentile_combined'].notna()]

    print(f"\n总数: {len(high_samples)}")

    if len(boltz2_high) > 0:
        b_top10 = (boltz2_high['percentile_boltz2'] < 10).sum()
        b_top30 = (boltz2_high['percentile_boltz2'] < 30).sum()
        print(f"\nBoltz2 Single ({len(boltz2_high)} 样本):")
        print(f"  - Top 10%: {b_top10}/{len(boltz2_high)} ({b_top10/len(boltz2_high)*100:.1f}%)")
        print(f"  - Top 30%: {b_top30}/{len(boltz2_high)} ({b_top30/len(boltz2_high)*100:.1f}%)")

    if len(combined_high) > 0:
        c_top10 = (combined_high['percentile_combined'] < 10).sum()
        c_top30 = (combined_high['percentile_combined'] < 30).sum()
        print(f"\nCombined ({len(combined_high)} 样本):")
        print(f"  - Top 10%: {c_top10}/{len(combined_high)} ({c_top10/len(combined_high)*100:.1f}%)")
        print(f"  - Top 30%: {c_top30}/{len(combined_high)} ({c_top30/len(combined_high)*100:.1f}%)")

print("\n全部训练样本统计:")
boltz2_valid = merged[merged['percentile_boltz2'].notna()]
combined_valid = merged[merged['percentile_combined'].notna()]

if len(boltz2_valid) > 0:
    print(f"\nBoltz2 Single ({len(boltz2_valid)}/{len(merged)} 样本):")
    print(f"  - 平均百分位: {boltz2_valid['percentile_boltz2'].mean():.2f}%")
    print(f"  - Top 30%样本数: {(boltz2_valid['percentile_boltz2'] < 30).sum()}")

if len(combined_valid) > 0:
    print(f"\nCombined ({len(combined_valid)}/{len(merged)} 样本):")
    print(f"  - 平均百分位: {combined_valid['percentile_combined'].mean():.2f}%")
    print(f"  - Top 30%样本数: {(combined_valid['percentile_combined'] < 30).sum()}")

print("\n" + "="*120)
print("完成!")
print("="*120)
