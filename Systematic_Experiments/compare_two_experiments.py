#!/usr/bin/env python3
"""对比两次实验的结果差异（seed=42 vs seed=2024）"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    print("=" * 70)
    print("对比两次实验结果")
    print("=" * 70)

    # 加载两次实验结果
    seed42 = pd.read_csv('Experiment_Seed42/all_results_summary.csv')
    seed2024 = pd.read_csv('Experiment_Seed2024/all_results_summary_seed2024.csv')

    # 创建对比key
    seed42['key'] = seed42['feature_name'] + '_' + seed42['model_type']
    seed2024['key'] = seed2024['feature_name'] + '_' + seed2024['model_type']

    # 合并
    comparison = seed42.merge(seed2024, on='key', suffixes=('_seed42', '_seed2024'))

    # 计算差异
    comparison['val_mean_diff'] = comparison['val_mean_seed2024'] - comparison['val_mean_seed42']
    comparison['val_mean_abs_diff'] = np.abs(comparison['val_mean_diff'])

    # 按差异排序
    comparison_sorted = comparison.sort_values('val_mean_abs_diff', ascending=False)

    print("\n=== 两次实验结果对比 ===\n")
    print(f"{'模型':<25} {'Seed=42':<12} {'Seed=2024':<12} {'差异':<10} {'变化率':<10}")
    print("-" * 70)

    for _, row in comparison_sorted.iterrows():
        name = row['feature_name_seed42']
        model = row['model_type_seed42'].upper()
        label = f"{name}_{model}"

        val42 = row['val_mean_seed42']
        val2024 = row['val_mean_seed2024']
        diff = row['val_mean_diff']

        # 计算变化率
        if val42 != 0:
            change_pct = (diff / abs(val42)) * 100
        else:
            change_pct = np.inf if diff != 0 else 0

        print(f"{label:<25} {val42:>6.3f}±{row['val_std_seed42']:.2f}  "
              f"{val2024:>6.3f}±{row['val_std_seed2024']:.2f}  "
              f"{diff:>+6.3f}   {change_pct:>+6.1f}%")

    # 统计分析
    print("\n" + "=" * 70)
    print("统计分析")
    print("=" * 70)

    print(f"\n平均绝对差异: {comparison['val_mean_abs_diff'].mean():.3f}")
    print(f"最大差异: {comparison['val_mean_abs_diff'].max():.3f}")
    print(f"最小差异: {comparison['val_mean_abs_diff'].min():.3f}")

    # 排名变化
    print("\n=== 排名变化 ===")
    seed42_sorted = seed42.sort_values('val_mean', ascending=False).reset_index(drop=True)
    seed2024_sorted = seed2024.sort_values('val_mean', ascending=False).reset_index(drop=True)

    seed42_sorted['rank_42'] = seed42_sorted.index + 1
    seed2024_sorted['rank_2024'] = seed2024_sorted.index + 1

    rank_comparison = seed42_sorted[['key', 'rank_42']].merge(
        seed2024_sorted[['key', 'rank_2024']], on='key'
    )
    rank_comparison['rank_change'] = rank_comparison['rank_42'] - rank_comparison['rank_2024']
    rank_comparison = rank_comparison.sort_values('rank_change', key=abs, ascending=False)

    print(f"\n{'模型':<30} {'Seed=42排名':<12} {'Seed=2024排名':<12} {'变化':<10}")
    print("-" * 70)
    for _, row in rank_comparison.head(12).iterrows():
        change = row['rank_change']
        arrow = "↑" if change > 0 else "↓" if change < 0 else "="
        print(f"{row['key']:<30} {row['rank_42']:<12} {row['rank_2024']:<12} "
              f"{arrow} {abs(change)}")

    # Top 3 对比
    print("\n=== Top 3 对比 ===")
    print("\nSeed=42 Top 3:")
    for i, row in seed42_sorted.head(3).iterrows():
        print(f"  {i+1}. {row['key']:<30} Spearman={row['val_mean']:.3f}")

    print("\nSeed=2024 Top 3:")
    for i, row in seed2024_sorted.head(3).iterrows():
        print(f"  {i+1}. {row['key']:<30} Spearman={row['val_mean']:.3f}")

    # 一致性分析
    print("\n=== 一致性分析 ===")
    top3_42 = set(seed42_sorted.head(3)['key'])
    top3_2024 = set(seed2024_sorted.head(3)['key'])
    intersection = top3_42 & top3_2024

    print(f"\nTop 3 重合: {len(intersection)}/3")
    print(f"重合模型: {', '.join(intersection)}")

    # 绘图对比
    plot_comparison(comparison, rank_comparison)

    # 保存结果
    comparison.to_csv('experiments_comparison.csv', index=False)
    rank_comparison.to_csv('rank_comparison.csv', index=False)

    print("\n对比结果已保存:")
    print("  - experiments_comparison.csv")
    print("  - rank_comparison.csv")
    print("  - comparison_plots.png")

    print("\n" + "=" * 70)
    print("对比分析完成！")
    print("=" * 70)


def plot_comparison(comparison, rank_comparison):
    """绘制对比图"""
    fig = plt.figure(figsize=(16, 10))

    # 1. 散点图：两次实验对比
    ax1 = plt.subplot(2, 2, 1)
    ax1.scatter(comparison['val_mean_seed42'], comparison['val_mean_seed2024'],
                alpha=0.6, s=100, edgecolors='black', linewidth=0.5)

    # 添加对角线
    min_val = min(comparison['val_mean_seed42'].min(), comparison['val_mean_seed2024'].min())
    max_val = max(comparison['val_mean_seed42'].max(), comparison['val_mean_seed2024'].max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='y=x')

    ax1.set_xlabel('Seed=42 Spearman', fontsize=12)
    ax1.set_ylabel('Seed=2024 Spearman', fontsize=12)
    ax1.set_title('Validation Performance Comparison', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 差异柱状图
    ax2 = plt.subplot(2, 2, 2)
    comparison_sorted = comparison.sort_values('val_mean_diff')
    x = np.arange(len(comparison_sorted))
    colors = ['red' if d < 0 else 'green' for d in comparison_sorted['val_mean_diff']]

    ax2.barh(x, comparison_sorted['val_mean_diff'], color=colors, alpha=0.6)
    ax2.set_yticks(x)
    ax2.set_yticklabels(comparison_sorted['key'], fontsize=8)
    ax2.set_xlabel('Difference (Seed2024 - Seed42)', fontsize=12)
    ax2.set_title('Performance Difference', fontsize=14)
    ax2.axvline(0, color='black', linestyle='--', linewidth=1)
    ax2.grid(True, alpha=0.3, axis='x')

    # 3. 排名变化
    ax3 = plt.subplot(2, 2, 3)
    rank_sorted = rank_comparison.sort_values('rank_change', key=abs, ascending=False)
    x = np.arange(len(rank_sorted))
    colors = ['red' if c < 0 else 'green' if c > 0 else 'gray'
              for c in rank_sorted['rank_change']]

    ax3.barh(x, rank_sorted['rank_change'], color=colors, alpha=0.6)
    ax3.set_yticks(x)
    ax3.set_yticklabels(rank_sorted['key'], fontsize=8)
    ax3.set_xlabel('Rank Change (Seed42 - Seed2024)', fontsize=12)
    ax3.set_title('Ranking Changes', fontsize=14)
    ax3.axvline(0, color='black', linestyle='--', linewidth=1)
    ax3.grid(True, alpha=0.3, axis='x')

    # 4. 标准差对比
    ax4 = plt.subplot(2, 2, 4)
    x = np.arange(len(comparison))
    width = 0.35

    ax4.bar(x - width/2, comparison['val_std_seed42'], width,
            label='Seed=42', alpha=0.7)
    ax4.bar(x + width/2, comparison['val_std_seed2024'], width,
            label='Seed=2024', alpha=0.7)

    ax4.set_xlabel('Model', fontsize=12)
    ax4.set_ylabel('Standard Deviation', fontsize=12)
    ax4.set_title('Stability Comparison (CV Std)', fontsize=14)
    ax4.set_xticks(x)
    ax4.set_xticklabels(comparison['key'], rotation=45, ha='right', fontsize=7)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('comparison_plots.png', dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    main()
