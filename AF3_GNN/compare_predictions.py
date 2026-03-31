"""
对比两种配置的预测结果

对比:
1. af3_single_only (seed=456) - 最佳性能
2. esm2_af3_combined (seed=42) - 最稳定

分析:
- Top 1000候选的重叠率
- 排名变化
- 预测值相关性
- 哪些候选在两种配置下都是Top候选
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    print("="*100)
    print("with_receptor 预测结果对比分析")
    print("="*100)

    # 读取两种配置的预测结果
    pred_dir = Path('../Candidates_Prediction')

    print("\n加载预测结果...")
    df_af3 = pd.read_csv(pred_dir / 'with_receptor_af3_single_only_seed456_predictions.csv')
    df_combined = pd.read_csv(pred_dir / 'with_receptor_esm2_af3_combined_seed42_predictions.csv')

    print(f"✓ af3_single_only: {len(df_af3)} 个预测")
    print(f"✓ esm2_af3_combined: {len(df_combined)} 个预测")

    # 合并两个结果
    df_merge = df_af3[['name', 'predicted_sensing_fold', 'rank', 'percentile']].merge(
        df_combined[['name', 'predicted_sensing_fold', 'rank', 'percentile']],
        on='name',
        suffixes=('_af3', '_combined')
    )

    print(f"\n共同预测的样本数: {len(df_merge)}")

    # ========== 1. 预测值相关性 ==========
    print("\n" + "="*100)
    print("1. 预测值相关性分析")
    print("="*100)

    spearman_rho, spearman_p = spearmanr(df_merge['predicted_sensing_fold_af3'],
                                          df_merge['predicted_sensing_fold_combined'])
    pearson_r, pearson_p = pearsonr(df_merge['predicted_sensing_fold_af3'],
                                     df_merge['predicted_sensing_fold_combined'])

    print(f"\nSpearman 相关系数: {spearman_rho:.4f} (p={spearman_p:.4e})")
    print(f"Pearson 相关系数: {pearson_r:.4f} (p={pearson_p:.4e})")

    # ========== 2. 预测值分布对比 ==========
    print("\n" + "="*100)
    print("2. 预测值分布对比")
    print("="*100)

    stats_df = pd.DataFrame({
        '配置': ['af3_single_only', 'esm2_af3_combined'],
        '最小值': [df_merge['predicted_sensing_fold_af3'].min(),
                   df_merge['predicted_sensing_fold_combined'].min()],
        '最大值': [df_merge['predicted_sensing_fold_af3'].max(),
                   df_merge['predicted_sensing_fold_combined'].max()],
        '范围': [df_merge['predicted_sensing_fold_af3'].max() - df_merge['predicted_sensing_fold_af3'].min(),
                df_merge['predicted_sensing_fold_combined'].max() - df_merge['predicted_sensing_fold_combined'].min()],
        '均值': [df_merge['predicted_sensing_fold_af3'].mean(),
                df_merge['predicted_sensing_fold_combined'].mean()],
        '标准差': [df_merge['predicted_sensing_fold_af3'].std(),
                  df_merge['predicted_sensing_fold_combined'].std()],
        '中位数': [df_merge['predicted_sensing_fold_af3'].median(),
                  df_merge['predicted_sensing_fold_combined'].median()]
    })

    print(f"\n{stats_df.to_string(index=False)}")

    # ========== 3. Top 1000 重叠分析 ==========
    print("\n" + "="*100)
    print("3. Top候选重叠分析")
    print("="*100)

    for top_n in [10, 50, 100, 500, 1000]:
        top_af3 = set(df_merge.nsmallest(top_n, 'rank_af3')['name'])
        top_combined = set(df_merge.nsmallest(top_n, 'rank_combined')['name'])

        overlap = top_af3 & top_combined
        overlap_rate = len(overlap) / top_n * 100

        print(f"\nTop {top_n:4d}:")
        print(f"  重叠数: {len(overlap)}/{top_n}")
        print(f"  重叠率: {overlap_rate:.1f}%")
        print(f"  仅af3: {len(top_af3 - top_combined)}")
        print(f"  仅combined: {len(top_combined - top_af3)}")

    # ========== 4. 排名变化分析 ==========
    print("\n" + "="*100)
    print("4. 排名变化分析")
    print("="*100)

    df_merge['rank_diff'] = df_merge['rank_combined'] - df_merge['rank_af3']
    df_merge['rank_diff_abs'] = df_merge['rank_diff'].abs()

    print(f"\n排名差异统计:")
    print(f"  平均差异: {df_merge['rank_diff_abs'].mean():.0f} 名")
    print(f"  中位数差异: {df_merge['rank_diff_abs'].median():.0f} 名")
    print(f"  最大差异: {df_merge['rank_diff_abs'].max():.0f} 名")

    # 排名显著提升/下降的候选
    print(f"\n排名显著变化的候选 (差异 > 5000名):")

    large_diff = df_merge[df_merge['rank_diff_abs'] > 5000].sort_values('rank_diff')

    print(f"\naf3配置下排名更高 (combined排名下降):")
    top_in_af3 = large_diff[large_diff['rank_diff'] > 0].head(10)
    for _, row in top_in_af3.iterrows():
        print(f"  {row['name']:<40} af3={row['rank_af3']:5d}, combined={row['rank_combined']:5d}, "
              f"diff={row['rank_diff']:+5.0f}")

    print(f"\ncombined配置下排名更高 (af3排名下降):")
    top_in_combined = large_diff[large_diff['rank_diff'] < 0].tail(10)
    for _, row in top_in_combined.iterrows():
        print(f"  {row['name']:<40} af3={row['rank_af3']:5d}, combined={row['rank_combined']:5d}, "
              f"diff={row['rank_diff']:+5.0f}")

    # ========== 5. 一致性高的Top候选 ==========
    print("\n" + "="*100)
    print("5. 两种配置都认为是Top候选 (高一致性)")
    print("="*100)

    # 两种配置都在Top 100的候选
    top100_af3 = set(df_merge.nsmallest(100, 'rank_af3')['name'])
    top100_combined = set(df_merge.nsmallest(100, 'rank_combined')['name'])
    consistent_top100 = top100_af3 & top100_combined

    print(f"\n两种配置都在Top 100的候选 (共{len(consistent_top100)}个):")
    consistent_df = df_merge[df_merge['name'].isin(consistent_top100)].copy()
    consistent_df['avg_rank'] = (consistent_df['rank_af3'] + consistent_df['rank_combined']) / 2
    consistent_df = consistent_df.sort_values('avg_rank')

    print(f"\n{'排名':<6} {'候选名称':<40} {'AF3排名':<10} {'Combined排名':<12} {'平均排名':<10}")
    print("-"*100)
    for i, (_, row) in enumerate(consistent_df.head(20).iterrows(), 1):
        print(f"{i:<6} {row['name']:<40} {row['rank_af3']:<10.0f} {row['rank_combined']:<12.0f} "
              f"{row['avg_rank']:<10.1f}")

    # ========== 6. 保存结果 ==========
    print("\n" + "="*100)
    print("6. 保存对比结果")
    print("="*100)

    output_dir = Path('../Candidates_Prediction')

    # 保存完整对比
    comparison_file = output_dir / 'with_receptor_comparison_af3_vs_combined.csv'
    df_merge.to_csv(comparison_file, index=False)
    print(f"\n✓ 完整对比: {comparison_file}")

    # 保存一致性Top候选
    consistent_file = output_dir / 'with_receptor_consistent_top100.csv'
    consistent_df.to_csv(consistent_file, index=False)
    print(f"✓ 一致性Top 100: {consistent_file}")

    # 保存排名变化大的候选
    large_diff_file = output_dir / 'with_receptor_large_rank_changes.csv'
    large_diff.to_csv(large_diff_file, index=False)
    print(f"✓ 排名大变化: {large_diff_file}")

    # ========== 7. 推荐策略 ==========
    print("\n" + "="*100)
    print("7. 实验设计推荐")
    print("="*100)

    print(f"\n策略1: 保守策略 (高一致性)")
    print(f"  选择: 两种配置都在Top 100的{len(consistent_top100)}个候选")
    print(f"  理由: 两种模型一致认为是高潜力候选，可靠性最高")

    print(f"\n策略2: 扩展策略 (af3优先)")
    print(f"  选择: af3_single排名Top 100 ({len(top100_af3)}个)")
    print(f"  理由: af3_single性能最高 (Spearman=0.68)")

    print(f"\n策略3: 综合策略")
    print(f"  选择: 两种配置Top 100的并集 ({len(top100_af3 | top100_combined)}个)")
    print(f"  理由: 覆盖两种模型的高潜力候选，最大化发现机会")

    print("\n" + "="*100)
    print("对比分析完成！")
    print("="*100)


if __name__ == "__main__":
    main()
