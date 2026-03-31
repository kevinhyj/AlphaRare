"""
汇总和分析Top-4模型的多随机种子评测结果

作者：Claude Code
日期：2025-11-12
"""

import json
import numpy as np
from pathlib import Path
from scipy import stats
import pandas as pd


def load_config_results(config_name, config_dir):
    """加载指定配置的所有种子结果"""
    results_dir = Path(config_dir)

    if not results_dir.exists():
        return None

    seed_results = []
    for json_file in results_dir.glob('seed_*.json'):
        with open(json_file, 'r') as f:
            result = json.load(f)
            seed_results.append(result)

    if not seed_results:
        return None

    # 按种子排序
    seed_results.sort(key=lambda x: x['seed'])

    # 计算跨种子统计量
    all_means = [r['mean_rho'] for r in seed_results]
    all_within_stds = [r['within_seed_std'] for r in seed_results]

    final_mean = np.mean(all_means)
    final_std = np.std(all_means)  # 跨种子std
    final_stderr = final_std / np.sqrt(len(all_means))  # 标准误
    avg_within_std = np.mean(all_within_stds)

    # 95% 置信区间
    ci_95 = stats.t.interval(0.95, len(all_means)-1,
                              loc=final_mean,
                              scale=final_stderr)

    return {
        'config_name': config_name,
        'num_seeds': len(seed_results),
        'mean_rho': final_mean,
        'across_seed_std': final_std,
        'across_seed_stderr': final_stderr,
        'avg_within_seed_std': avg_within_std,
        'ci_95_lower': ci_95[0],
        'ci_95_upper': ci_95[1],
        'min_rho': min(all_means),
        'max_rho': max(all_means),
        'seed_results': seed_results,
        'all_means': all_means
    }


def main():
    """主函数"""
    print("=" * 80)
    print("Top-4 模型多随机种子评测结果汇总")
    print("=" * 80)
    print()

    # 配置列表
    configs = [
        ('single_layer_topk12', 'results/multi_seed/seeds'),
        ('single_layer_topk8', 'results/multi_seed/single_layer_topk8'),
        ('single_layer_topk16', 'results/multi_seed/single_layer_topk16'),
        ('multilayer_topk12_mix', 'results/multi_seed/multilayer_topk12_mix'),
    ]

    all_results = []

    # 加载所有结果
    for config_name, config_dir in configs:
        print(f"加载配置: {config_name}")
        result = load_config_results(config_name, config_dir)

        if result:
            all_results.append(result)
            print(f"  ✓ 已完成 {result['num_seeds']}/8 个种子")
        else:
            print(f"  ✗ 未找到结果")
        print()

    if not all_results:
        print("错误: 未找到任何结果")
        return

    # 按mean_rho排序
    all_results.sort(key=lambda x: x['mean_rho'], reverse=True)

    # 打印汇总表格
    print("=" * 80)
    print("结果汇总表")
    print("=" * 80)
    print()

    # 创建表格
    table_data = []
    for i, result in enumerate(all_results, 1):
        table_data.append({
            '排名': i,
            '配置': result['config_name'],
            'Mean Rho': f"{result['mean_rho']:.4f}",
            '±Std': f"{result['across_seed_std']:.4f}",
            '95% CI': f"[{result['ci_95_lower']:.4f}, {result['ci_95_upper']:.4f}]",
            'Range': f"[{result['min_rho']:.4f}, {result['max_rho']:.4f}]",
            '种子数': f"{result['num_seeds']}/8"
        })

    df = pd.DataFrame(table_data)
    print(df.to_string(index=False))
    print()

    # 详细结果
    print("=" * 80)
    print("各配置详细结果")
    print("=" * 80)
    print()

    for result in all_results:
        print(f"【{result['config_name']}】")
        print(f"  Mean Val Rho: {result['mean_rho']:.4f} ± {result['across_seed_std']:.4f}")
        print(f"  Standard Error: {result['across_seed_stderr']:.4f}")
        print(f"  95% CI: [{result['ci_95_lower']:.4f}, {result['ci_95_upper']:.4f}]")
        print(f"  Range: [{result['min_rho']:.4f}, {result['max_rho']:.4f}]")
        print(f"  Avg Within-seed Std: {result['avg_within_seed_std']:.4f}")
        print()

        print("  各种子结果:")
        for seed_result in result['seed_results']:
            print(f"    Seed {seed_result['seed']:5d}: "
                  f"{seed_result['mean_rho']:.4f} ± {seed_result['within_seed_std']:.4f}")
        print()

    # 统计显著性检验
    if len(all_results) >= 2:
        print("=" * 80)
        print("统计显著性检验 (Paired t-test)")
        print("=" * 80)
        print()

        # 对前两名进行t检验
        top1, top2 = all_results[0], all_results[1]

        if len(top1['all_means']) == len(top2['all_means']):
            t_stat, p_value = stats.ttest_rel(top1['all_means'], top2['all_means'])
            print(f"{top1['config_name']} vs {top2['config_name']}:")
            print(f"  t-statistic: {t_stat:.4f}")
            print(f"  p-value: {p_value:.4f}")

            if p_value < 0.05:
                print(f"  → {top1['config_name']} 显著优于 {top2['config_name']} (p < 0.05)")
            else:
                print(f"  → 差异不显著 (p >= 0.05)")
        else:
            print("警告: 种子数量不匹配，无法进行配对t检验")
        print()

    # 保存结果
    output_file = Path('results/multi_seed/top4_summary.json')
    output_file.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        'results': [{k: v for k, v in r.items() if k != 'seed_results'}
                    for r in all_results],
        'detailed_results': all_results
    }

    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"结果已保存: {output_file}")
    print()

    print("=" * 80)
    print("✅ 汇总完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
