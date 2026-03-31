"""
分析 with_receptor 实验结果

汇总并对比:
- 3种节点特征 (esm2_only, af3_single_only, esm2_af3_combined)
- 3个随机种子 (42, 123, 456)
- 9个实验的5折交叉验证结果

生成:
1. 完整结果表格
2. 按变体分组的统计
3. 按种子分组的稳定性分析
4. 最佳配置推荐
"""

import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats


def load_all_results():
    """加载所有实验结果"""

    variants = ['esm2_only', 'af3_single_only', 'esm2_af3_combined']
    seeds = [42, 123, 456]

    results = []
    missing = []

    for variant in variants:
        for seed in seeds:
            result_dir = Path(f'results/with_receptor_{variant}_seed{seed}')
            summary_file = result_dir / 'summary.pkl'

            if summary_file.exists():
                with open(summary_file, 'rb') as f:
                    summary = pickle.load(f)

                # 提取5折结果
                fold_rhos = [fold['val_rho'] for fold in summary['fold_results']]

                results.append({
                    'variant': variant,
                    'seed': seed,
                    'mean_rho': summary['mean_val_rho'],
                    'std_rho': summary['std_val_rho'],
                    'fold1_rho': fold_rhos[0],
                    'fold2_rho': fold_rhos[1],
                    'fold3_rho': fold_rhos[2],
                    'fold4_rho': fold_rhos[3],
                    'fold5_rho': fold_rhos[4],
                    'node_dim': summary['node_dim']
                })
            else:
                missing.append(f"{variant}_seed{seed}")

    if missing:
        print(f"⚠️  缺失结果: {', '.join(missing)}\n")

    return pd.DataFrame(results)


def print_section_header(title):
    """打印章节标题"""
    print("\n" + "="*100)
    print(title)
    print("="*100)


def main():
    print("="*100)
    print("with_receptor 实验结果分析")
    print("="*100)

    # 加载结果
    print("\n加载实验结果...")
    df = load_all_results()

    if len(df) == 0:
        print("未找到任何结果文件!")
        return

    print(f"✓ 加载了 {len(df)} 个实验结果\n")

    # ========== 1. 完整结果表格 ==========
    print_section_header("1. 完整实验结果")

    # 添加排名
    df_sorted = df.sort_values('mean_rho', ascending=False).reset_index(drop=True)
    df_sorted['rank'] = df_sorted.index + 1

    print(f"\n{'排名':<6} {'节点特征':<25} {'种子':<8} {'节点维度':<10} "
          f"{'平均Rho':<12} {'标准差':<10}")
    print("-"*100)

    for _, row in df_sorted.iterrows():
        print(f"{row['rank']:<6} {row['variant']:<25} {row['seed']:<8} "
              f"{row['node_dim']:<10} {row['mean_rho']:<12.4f} {row['std_rho']:<10.4f}")

    print("-"*100)

    # 最佳配置
    best_row = df_sorted.iloc[0]
    print(f"\n🏆 最佳配置:")
    print(f"   节点特征: {best_row['variant']}")
    print(f"   种子: {best_row['seed']}")
    print(f"   平均 Spearman: {best_row['mean_rho']:.4f} ± {best_row['std_rho']:.4f}")

    # ========== 2. 按节点特征分组统计 ==========
    print_section_header("2. 按节点特征分组统计")

    variant_groups = df.groupby('variant').agg({
        'mean_rho': ['mean', 'std', 'min', 'max'],
        'node_dim': 'first'
    }).round(4)

    print("\n节点特征对比 (跨3个种子):")
    print("-"*100)
    print(f"{'节点特征':<25} {'节点维度':<10} {'平均Rho':<12} {'标准差':<10} "
          f"{'最小值':<10} {'最大值':<10}")
    print("-"*100)

    for variant in ['esm2_only', 'af3_single_only', 'esm2_af3_combined']:
        if variant in variant_groups.index:
            stats_row = variant_groups.loc[variant]
            node_dim = int(stats_row[('node_dim', 'first')])
            mean = stats_row[('mean_rho', 'mean')]
            std = stats_row[('mean_rho', 'std')]
            min_val = stats_row[('mean_rho', 'min')]
            max_val = stats_row[('mean_rho', 'max')]

            print(f"{variant:<25} {node_dim:<10} {mean:<12.4f} {std:<10.4f} "
                  f"{min_val:<10.4f} {max_val:<10.4f}")

    print("-"*100)

    # 统计检验
    print("\n节点特征间的统计检验 (Paired t-test):")
    print("-"*100)

    variants = ['esm2_only', 'af3_single_only', 'esm2_af3_combined']

    for i in range(len(variants)):
        for j in range(i+1, len(variants)):
            var1 = variants[i]
            var2 = variants[j]

            rhos1 = df[df['variant'] == var1]['mean_rho'].values
            rhos2 = df[df['variant'] == var2]['mean_rho'].values

            if len(rhos1) == len(rhos2) and len(rhos1) > 0:
                t_stat, p_val = stats.ttest_rel(rhos1, rhos2)
                sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))

                mean_diff = np.mean(rhos1) - np.mean(rhos2)

                print(f"{var1:<25} vs {var2:<25}: "
                      f"Δ={mean_diff:+.4f}, t={t_stat:.3f}, p={p_val:.4f} {sig}")

    print("-"*100)
    print("显著性: *** p<0.001, ** p<0.01, * p<0.05, ns=不显著")

    # ========== 3. 按种子分组 - 稳定性分析 ==========
    print_section_header("3. 随机种子稳定性分析")

    seed_groups = df.groupby('seed').agg({
        'mean_rho': ['mean', 'std']
    }).round(4)

    print("\n种子性能对比 (跨3种节点特征):")
    print("-"*100)
    print(f"{'种子':<10} {'平均Rho':<15} {'标准差':<15}")
    print("-"*100)

    for seed in [42, 123, 456]:
        if seed in seed_groups.index:
            stats_row = seed_groups.loc[seed]
            mean = stats_row[('mean_rho', 'mean')]
            std = stats_row[('mean_rho', 'std')]

            print(f"{seed:<10} {mean:<15.4f} {std:<15.4f}")

    print("-"*100)

    # ========== 4. 5折详细分析 ==========
    print_section_header("4. 5折交叉验证详细分析")

    print("\n每个实验的5折Spearman值:")
    print("-"*100)
    print(f"{'节点特征':<25} {'种子':<8} {'Fold1':<10} {'Fold2':<10} "
          f"{'Fold3':<10} {'Fold4':<10} {'Fold5':<10} {'平均':<10}")
    print("-"*100)

    for _, row in df_sorted.iterrows():
        print(f"{row['variant']:<25} {row['seed']:<8} "
              f"{row['fold1_rho']:<10.4f} {row['fold2_rho']:<10.4f} "
              f"{row['fold3_rho']:<10.4f} {row['fold4_rho']:<10.4f} "
              f"{row['fold5_rho']:<10.4f} {row['mean_rho']:<10.4f}")

    print("-"*100)

    # ========== 5. 保存结果 ==========
    print_section_header("5. 保存结果")

    output_dir = Path('results/with_receptor_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存完整结果
    results_file = output_dir / 'all_results.csv'
    df_sorted.to_csv(results_file, index=False)
    print(f"\n✓ 完整结果: {results_file}")

    # 保存节点特征对比
    variant_comparison = variant_groups.copy()
    variant_comparison.columns = ['_'.join(col).strip('_') for col in variant_comparison.columns]
    variant_file = output_dir / 'variant_comparison.csv'
    variant_comparison.to_csv(variant_file)
    print(f"✓ 节点特征对比: {variant_file}")

    # 保存种子对比
    seed_comparison = seed_groups.copy()
    seed_comparison.columns = ['_'.join(col).strip('_') for col in seed_comparison.columns]
    seed_file = output_dir / 'seed_comparison.csv'
    seed_comparison.to_csv(seed_file)
    print(f"✓ 种子对比: {seed_file}")

    # ========== 6. 推荐 ==========
    print_section_header("6. 推荐配置")

    # 按节点特征的平均性能
    variant_means = df.groupby('variant')['mean_rho'].mean().sort_values(ascending=False)

    print("\n推荐节点特征 (基于跨种子平均性能):")
    print("-"*100)

    for rank, (variant, mean_rho) in enumerate(variant_means.items(), 1):
        variant_data = df[df['variant'] == variant]
        std = variant_data['mean_rho'].std()
        node_dim = variant_data['node_dim'].iloc[0]

        medal = "🥇" if rank == 1 else ("🥈" if rank == 2 else "🥉")

        print(f"{medal} {rank}. {variant:<25} (节点维度: {node_dim})")
        print(f"      平均性能: {mean_rho:.4f} ± {std:.4f}")

        # 显示该变体在各种子下的表现
        seeds_perf = variant_data.set_index('seed')['mean_rho'].to_dict()
        print(f"      各种子: seed42={seeds_perf.get(42, 0):.4f}, "
              f"seed123={seeds_perf.get(123, 0):.4f}, "
              f"seed456={seeds_perf.get(456, 0):.4f}")
        print()

    print("-"*100)

    # 最稳定配置
    print("\n最稳定的节点特征 (跨种子标准差最小):")
    variant_stds = df.groupby('variant')['mean_rho'].std().sort_values()
    most_stable = variant_stds.index[0]
    most_stable_std = variant_stds.iloc[0]

    print(f"⭐ {most_stable}")
    print(f"   跨种子标准差: {most_stable_std:.4f}")
    print(f"   平均性能: {variant_means[most_stable]:.4f}")

    print("\n" + "="*100)
    print("分析完成!")
    print("="*100)


if __name__ == "__main__":
    main()
