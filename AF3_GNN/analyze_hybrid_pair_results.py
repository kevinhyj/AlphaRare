"""
分析混合边特征实验结果

对比:
1. 混合边特征 (monomer 128D + with_receptor 128D = 256D)
2. with_receptor边特征 (128D)
3. monomer边特征 (128D)

看看混合边特征是否能进一步提升性能
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from scipy import stats


def load_hybrid_results():
    """加载混合边特征实验结果"""

    experiments = {
        'af3_single_only': {
            'seed42': 'hybrid_pair_af3_single_only_seed42',
            'seed123': 'hybrid_pair_af3_single_only_seed123',
            'seed456': 'hybrid_pair_af3_single_only_seed456',
        },
        'esm2_af3_combined': {
            'seed42': 'hybrid_pair_esm2_af3_combined_seed42',
            'seed123': 'hybrid_pair_esm2_af3_combined_seed123',
            'seed456': 'hybrid_pair_esm2_af3_combined_seed456',
        }
    }

    results = []

    for variant, seeds in experiments.items():
        for seed_name, exp_name in seeds.items():
            summary_file = Path(f'results/{exp_name}/summary.pkl')

            if summary_file.exists():
                with open(summary_file, 'rb') as f:
                    data = pickle.load(f)

                seed = data['seed']
                results.append({
                    'variant': variant,
                    'seed': seed,
                    'mean_rho': data['mean_val_rho'],
                    'std_rho': data['std_val_rho'],
                    'edge_type': 'hybrid_pair',
                    'edge_dim': 256
                })

    return pd.DataFrame(results)


def load_with_receptor_results():
    """加载with_receptor实验结果（边特征128D）"""

    experiments = {
        'esm2_only': {
            'seed42': 'with_receptor_esm2_only_seed42',
            'seed123': 'with_receptor_esm2_only_seed123',
            'seed456': 'with_receptor_esm2_only_seed456',
        },
        'af3_single_only': {
            'seed42': 'with_receptor_af3_single_only_seed42',
            'seed123': 'with_receptor_af3_single_only_seed123',
            'seed456': 'with_receptor_af3_single_only_seed456',
        },
        'esm2_af3_combined': {
            'seed42': 'with_receptor_esm2_af3_combined_seed42',
            'seed123': 'with_receptor_esm2_af3_combined_seed123',
            'seed456': 'with_receptor_esm2_af3_combined_seed456',
        }
    }

    results = []

    for variant, seeds in experiments.items():
        for seed_name, exp_name in seeds.items():
            summary_file = Path(f'results/{exp_name}/summary.pkl')

            if summary_file.exists():
                with open(summary_file, 'rb') as f:
                    data = pickle.load(f)

                seed = data['seed']
                results.append({
                    'variant': variant,
                    'seed': seed,
                    'mean_rho': data['mean_val_rho'],
                    'std_rho': data['std_val_rho'],
                    'edge_type': 'with_receptor_only',
                    'edge_dim': 128
                })

    return pd.DataFrame(results)


def main():
    print("="*100)
    print("混合边特征实验结果分析")
    print("="*100)

    # 加载结果
    hybrid_df = load_hybrid_results()
    with_receptor_df = load_with_receptor_results()

    print(f"\n加载混合边特征实验: {len(hybrid_df)} 个配置")
    print(f"加载with_receptor实验: {len(with_receptor_df)} 个配置")

    # ========== 1. 混合边特征实验结果 ==========
    print("\n" + "="*100)
    print("1. 混合边特征实验结果 (边特征256D: monomer 128D + with_receptor 128D)")
    print("="*100)

    hybrid_summary = hybrid_df.groupby('variant').agg({
        'mean_rho': ['mean', 'std', 'min', 'max'],
        'seed': 'count'
    }).round(4)

    print(f"\n{hybrid_summary}")

    print("\n详细结果:")
    hybrid_sorted = hybrid_df.sort_values('mean_rho', ascending=False)
    print(f"\n{'排名':<6} {'变体':<25} {'种子':<8} {'平均Rho':<12} {'标准差':<12}")
    print("-"*100)
    for i, (_, row) in enumerate(hybrid_sorted.iterrows(), 1):
        print(f"{i:<6} {row['variant']:<25} {row['seed']:<8} {row['mean_rho']:<12.4f} {row['std_rho']:<12.4f}")

    # ========== 2. 对比with_receptor实验 ==========
    print("\n" + "="*100)
    print("2. 对比with_receptor实验 (边特征128D: with_receptor only)")
    print("="*100)

    # 只对比相同节点特征的配置
    variants_to_compare = ['af3_single_only', 'esm2_af3_combined']

    comparison_results = []

    for variant in variants_to_compare:
        hybrid_variant = hybrid_df[hybrid_df['variant'] == variant]
        wr_variant = with_receptor_df[with_receptor_df['variant'] == variant]

        if len(hybrid_variant) > 0 and len(wr_variant) > 0:
            hybrid_mean = hybrid_variant['mean_rho'].mean()
            hybrid_std = hybrid_variant['mean_rho'].std()
            hybrid_best = hybrid_variant['mean_rho'].max()

            wr_mean = wr_variant['mean_rho'].mean()
            wr_std = wr_variant['mean_rho'].std()
            wr_best = wr_variant['mean_rho'].max()

            comparison_results.append({
                'variant': variant,
                'hybrid_mean': hybrid_mean,
                'hybrid_std': hybrid_std,
                'hybrid_best': hybrid_best,
                'wr_mean': wr_mean,
                'wr_std': wr_std,
                'wr_best': wr_best,
                'diff_mean': hybrid_mean - wr_mean,
                'diff_best': hybrid_best - wr_best
            })

    comp_df = pd.DataFrame(comparison_results)

    print(f"\n{'节点特征':<25} {'混合边(均值)':<15} {'WR边(均值)':<15} {'差异':<12} {'混合边(最佳)':<15} {'WR边(最佳)':<15} {'差异':<12}")
    print("-"*100)
    for _, row in comp_df.iterrows():
        print(f"{row['variant']:<25} "
              f"{row['hybrid_mean']:.4f}±{row['hybrid_std']:.4f}  "
              f"{row['wr_mean']:.4f}±{row['wr_std']:.4f}  "
              f"{row['diff_mean']:+.4f}    "
              f"{row['hybrid_best']:.4f}          "
              f"{row['wr_best']:.4f}          "
              f"{row['diff_best']:+.4f}")

    # ========== 3. 统计显著性检验 ==========
    print("\n" + "="*100)
    print("3. 统计显著性检验 (配对t检验)")
    print("="*100)

    for variant in variants_to_compare:
        hybrid_variant = hybrid_df[hybrid_df['variant'] == variant].sort_values('seed')
        wr_variant = with_receptor_df[with_receptor_df['variant'] == variant].sort_values('seed')

        if len(hybrid_variant) == len(wr_variant) and len(hybrid_variant) >= 3:
            t_stat, p_value = stats.ttest_rel(hybrid_variant['mean_rho'], wr_variant['mean_rho'])

            print(f"\n{variant}:")
            print(f"  混合边: {hybrid_variant['mean_rho'].values}")
            print(f"  WR边: {wr_variant['mean_rho'].values}")
            print(f"  t统计量: {t_stat:.4f}")
            print(f"  p值: {p_value:.4f}")

            if p_value < 0.05:
                if t_stat > 0:
                    print(f"  结论: 混合边显著优于WR边 (p<0.05) ✓")
                else:
                    print(f"  结论: WR边显著优于混合边 (p<0.05)")
            else:
                print(f"  结论: 无显著差异 (p≥0.05)")

    # ========== 4. 最佳配置推荐 ==========
    print("\n" + "="*100)
    print("4. 最佳配置推荐")
    print("="*100)

    # 合并所有结果
    all_results = pd.concat([hybrid_df, with_receptor_df], ignore_index=True)

    # 只看af3_single和combined
    all_results_filtered = all_results[all_results['variant'].isin(variants_to_compare)]

    # 按性能排序
    top_configs = all_results_filtered.sort_values('mean_rho', ascending=False).head(10)

    print(f"\nTop 10 配置（所有边特征类型）:")
    print(f"\n{'排名':<6} {'节点特征':<25} {'边特征':<20} {'种子':<8} {'平均Rho':<12} {'标准差':<12}")
    print("-"*100)
    for i, (_, row) in enumerate(top_configs.iterrows(), 1):
        edge_desc = f"{row['edge_type']} ({row['edge_dim']}D)"
        marker = "⭐" if i <= 3 else ""
        print(f"{i:<6} {row['variant']:<25} {edge_desc:<20} {row['seed']:<8} "
              f"{row['mean_rho']:<12.4f} {row['std_rho']:<12.4f} {marker}")

    # ========== 5. 结论和建议 ==========
    print("\n" + "="*100)
    print("5. 结论和建议")
    print("="*100)

    # 找到最佳配置
    best_hybrid = hybrid_df.loc[hybrid_df['mean_rho'].idxmax()]
    best_wr = with_receptor_df[with_receptor_df['variant'].isin(variants_to_compare)].loc[
        with_receptor_df[with_receptor_df['variant'].isin(variants_to_compare)]['mean_rho'].idxmax()
    ]

    print(f"\n最佳混合边配置:")
    print(f"  节点特征: {best_hybrid['variant']}")
    print(f"  边特征: hybrid_pair (256D)")
    print(f"  随机种子: {best_hybrid['seed']}")
    print(f"  平均Spearman: {best_hybrid['mean_rho']:.4f} ± {best_hybrid['std_rho']:.4f}")

    print(f"\n最佳WR边配置:")
    print(f"  节点特征: {best_wr['variant']}")
    print(f"  边特征: with_receptor_only (128D)")
    print(f"  随机种子: {best_wr['seed']}")
    print(f"  平均Spearman: {best_wr['mean_rho']:.4f} ± {best_wr['std_rho']:.4f}")

    print(f"\n性能对比:")
    if best_hybrid['mean_rho'] > best_wr['mean_rho']:
        improvement = (best_hybrid['mean_rho'] - best_wr['mean_rho']) / best_wr['mean_rho'] * 100
        print(f"  混合边特征优于WR边特征: {improvement:+.1f}%")
    else:
        decline = (best_wr['mean_rho'] - best_hybrid['mean_rho']) / best_wr['mean_rho'] * 100
        print(f"  WR边特征优于混合边特征: {decline:+.1f}%")

    # 分析变体表现
    print(f"\n按节点特征变体分析:")
    for variant in variants_to_compare:
        hybrid_mean = hybrid_df[hybrid_df['variant'] == variant]['mean_rho'].mean()
        wr_mean = with_receptor_df[with_receptor_df['variant'] == variant]['mean_rho'].mean()

        print(f"\n  {variant}:")
        print(f"    混合边平均: {hybrid_mean:.4f}")
        print(f"    WR边平均: {wr_mean:.4f}")

        if hybrid_mean > wr_mean:
            print(f"    → 混合边更好 ({(hybrid_mean - wr_mean) / wr_mean * 100:+.1f}%)")
        else:
            print(f"    → WR边更好 ({(wr_mean - hybrid_mean) / wr_mean * 100:+.1f}%)")

    # 保存对比结果
    print("\n" + "="*100)
    print("6. 保存对比结果")
    print("="*100)

    output_file = Path('results/hybrid_vs_with_receptor_comparison.csv')
    all_results_filtered.to_csv(output_file, index=False)
    print(f"\n✓ 对比结果保存到: {output_file}")

    # 保存汇总统计
    summary_file = Path('results/hybrid_vs_with_receptor_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("="*100 + "\n")
        f.write("混合边特征 vs with_receptor边特征对比汇总\n")
        f.write("="*100 + "\n\n")

        f.write("最佳混合边配置:\n")
        f.write(f"  {best_hybrid['variant']}, seed={best_hybrid['seed']}, "
                f"Rho={best_hybrid['mean_rho']:.4f}±{best_hybrid['std_rho']:.4f}\n\n")

        f.write("最佳WR边配置:\n")
        f.write(f"  {best_wr['variant']}, seed={best_wr['seed']}, "
                f"Rho={best_wr['mean_rho']:.4f}±{best_wr['std_rho']:.4f}\n\n")

        f.write("结论:\n")
        if best_hybrid['mean_rho'] > best_wr['mean_rho']:
            improvement = (best_hybrid['mean_rho'] - best_wr['mean_rho']) / best_wr['mean_rho'] * 100
            f.write(f"  混合边特征优于WR边特征 {improvement:+.1f}%\n")
        else:
            decline = (best_wr['mean_rho'] - best_hybrid['mean_rho']) / best_wr['mean_rho'] * 100
            f.write(f"  WR边特征优于混合边特征 {decline:+.1f}%\n")

    print(f"✓ 汇总统计保存到: {summary_file}")

    print("\n" + "="*100)
    print("分析完成！")
    print("="*100)


if __name__ == "__main__":
    main()
