"""
分析和可视化GNN优化实验结果

作者：Claude Code
日期：2025-11-11
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_all_results(results_base):
    """加载所有实验结果"""
    results_base = Path(results_base)

    experiments = {
        'single_layer_full': '单层ESM2 + 完整图',
        'multilayer_full_no_mix': '多层ESM2 + 完整图（无ScalarMix）',
        'multilayer_full_with_mix': '多层ESM2 + 完整图（ScalarMix）',
        'single_layer_topk8': '单层ESM2 + TopK=8',
        'single_layer_topk12': '单层ESM2 + TopK=12',
        'single_layer_topk16': '单层ESM2 + TopK=16',
        'single_layer_topk24': '单层ESM2 + TopK=24',
        'multilayer_topk8_mix': '多层ESM2 + ScalarMix + TopK=8',
        'multilayer_topk12_mix': '多层ESM2 + ScalarMix + TopK=12',
        'multilayer_topk16_mix': '多层ESM2 + ScalarMix + TopK=16',
        'multilayer_topk24_mix': '多层ESM2 + ScalarMix + TopK=24',
    }

    all_results = []

    for exp_dir, exp_name in experiments.items():
        result_file = results_base / exp_dir / 'results.json'

        if not result_file.exists():
            print(f"警告: {exp_name} 结果文件不存在，跳过")
            continue

        with open(result_file, 'r') as f:
            data = json.load(f)

        all_results.append({
            'name': exp_name,
            'exp_dir': exp_dir,
            'mean_rho': data['mean_val_rho'],
            'std_rho': data['std_val_rho'],
            'fold_rhos': data['fold_rhos'],
            'config': data['config']
        })

    return all_results


def create_comparison_plots(all_results, output_dir):
    """创建对比图表"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 准备数据
    df = pd.DataFrame([{
        'name': r['name'],
        'mean_rho': r['mean_rho'],
        'std_rho': r['std_rho']
    } for r in all_results])

    # 按mean_rho排序
    df = df.sort_values('mean_rho', ascending=False)

    # 1. 主对比图
    fig, ax = plt.subplots(figsize=(14, 8))

    colors = []
    for name in df['name']:
        if 'TopK=8' in name:
            colors.append('#e74c3c')
        elif 'TopK=12' in name:
            colors.append('#e67e22')
        elif 'TopK=16' in name:
            colors.append('#f39c12')
        elif 'TopK=24' in name:
            colors.append('#f1c40f')
        elif 'ScalarMix' in name and '完整图' in name:
            colors.append('#27ae60')
        elif '完整图' in name:
            colors.append('#3498db')
        else:
            colors.append('#95a5a6')

    bars = ax.barh(range(len(df)), df['mean_rho'], xerr=df['std_rho'],
                    color=colors, alpha=0.8, capsize=5)

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df['name'])
    ax.set_xlabel('Mean Validation Spearman Rho', fontsize=12)
    ax.set_title('GNN优化实验结果对比', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    # 添加数值标签
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.text(row['mean_rho'] + 0.01, i, f"{row['mean_rho']:.4f}",
                va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / 'all_experiments_comparison.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"已保存: {output_dir / 'all_experiments_comparison.png'}")

    # 2. Top-K敏感性分析（单层 vs 多层）
    topk_results_single = []
    topk_results_multi = []

    for r in all_results:
        name = r['name']
        if 'TopK=' in name:
            k = int(name.split('TopK=')[1].split('）')[0])
            if '多层' in name:
                topk_results_multi.append({'k': k, 'rho': r['mean_rho'], 'std': r['std_rho']})
            else:
                topk_results_single.append({'k': k, 'rho': r['mean_rho'], 'std': r['std_rho']})

    if topk_results_single or topk_results_multi:
        fig, ax = plt.subplots(figsize=(10, 6))

        if topk_results_single:
            df_single = pd.DataFrame(topk_results_single).sort_values('k')
            ax.errorbar(df_single['k'], df_single['rho'], yerr=df_single['std'],
                       marker='o', linewidth=2, capsize=5, label='单层ESM2', color='#3498db')

        if topk_results_multi:
            df_multi = pd.DataFrame(topk_results_multi).sort_values('k')
            ax.errorbar(df_multi['k'], df_multi['rho'], yerr=df_multi['std'],
                       marker='s', linewidth=2, capsize=5, label='多层ESM2 + ScalarMix', color='#27ae60')

        ax.set_xlabel('Top-K值', fontsize=12)
        ax.set_ylabel('Validation Spearman Rho', fontsize=12)
        ax.set_title('Top-K稀疏性敏感性分析', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'topk_sensitivity.png', dpi=200, bbox_inches='tight')
        plt.close()
        print(f"已保存: {output_dir / 'topk_sensitivity.png'}")

    # 3. 完整图对比（单层 vs 多层 vs ScalarMix）
    full_graph_results = []
    for r in all_results:
        if '完整图' in r['name']:
            full_graph_results.append({
                'name': r['name'].replace('单层ESM2 + 完整图', '单层ESM2')
                                   .replace('多层ESM2 + 完整图（无ScalarMix）', '多层ESM2（无Mix）')
                                   .replace('多层ESM2 + 完整图（ScalarMix）', '多层ESM2（ScalarMix）'),
                'rho': r['mean_rho'],
                'std': r['std_rho']
            })

    if full_graph_results:
        fig, ax = plt.subplots(figsize=(8, 6))
        df_full = pd.DataFrame(full_graph_results)

        bars = ax.bar(range(len(df_full)), df_full['rho'], yerr=df_full['std'],
                     color=['#3498db', '#e67e22', '#27ae60'], alpha=0.8, capsize=5)

        ax.set_xticks(range(len(df_full)))
        ax.set_xticklabels(df_full['name'], rotation=15, ha='right')
        ax.set_ylabel('Validation Spearman Rho', fontsize=12)
        ax.set_title('完整图配置对比', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{df_full.iloc[i]["rho"]:.4f}',
                   ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        plt.savefig(output_dir / 'full_graph_comparison.png', dpi=200, bbox_inches='tight')
        plt.close()
        print(f"已保存: {output_dir / 'full_graph_comparison.png'}")

    # 4. 性能 vs 计算效率权衡图
    # 提取稀疏度和边数信息
    efficiency_data = []
    for r in all_results:
        config = r['config']
        if config.get('is_sparse'):
            # 从config中获取稀疏度信息（需要从原始数据读取）
            pass
        efficiency_data.append({
            'name': r['name'],
            'rho': r['mean_rho'],
            'is_sparse': config.get('is_sparse', False)
        })

    return df


def print_summary_table(all_results):
    """打印结果汇总表"""
    print("\n" + "="*80)
    print("GNN优化实验结果汇总表")
    print("="*80)

    df = pd.DataFrame([{
        '实验名称': r['name'],
        'Mean Rho': f"{r['mean_rho']:.4f}",
        'Std Rho': f"{r['std_rho']:.4f}",
        '参数量': f"{r['config']['num_params']:,}",
        '是否稀疏': '是' if r['config'].get('is_sparse', False) else '否',
        '是否ScalarMix': '是' if r['config']['use_scalar_mix'] else '否'
    } for r in all_results])

    # 按Mean Rho排序
    df['Mean Rho Numeric'] = df['Mean Rho'].astype(float)
    df = df.sort_values('Mean Rho Numeric', ascending=False)
    df = df.drop('Mean Rho Numeric', axis=1)

    print(df.to_string(index=False))
    print("="*80)

    # 找出最佳模型
    best_idx = np.argmax([r['mean_rho'] for r in all_results])
    best_result = all_results[best_idx]

    print(f"\n🏆 最佳模型: {best_result['name']}")
    print(f"   Validation Rho: {best_result['mean_rho']:.4f} ± {best_result['std_rho']:.4f}")
    print(f"   参数量: {best_result['config']['num_params']:,}")
    print(f"   使用ScalarMix: {'是' if best_result['config']['use_scalar_mix'] else '否'}")
    print(f"   稀疏图: {'是' if best_result['config'].get('is_sparse', False) else '否'}")

    return df


def analyze_scalar_mix_effect(all_results):
    """分析Scalar Mix的效果"""
    print("\n" + "="*80)
    print("Scalar Mix效果分析")
    print("="*80)

    # 比较完整图：有无Scalar Mix
    multilayer_no_mix = next((r for r in all_results if '无ScalarMix' in r['name']), None)
    multilayer_with_mix = next((r for r in all_results if 'ScalarMix' in r['name'] and '完整图' in r['name']), None)

    if multilayer_no_mix and multilayer_with_mix:
        improvement = multilayer_with_mix['mean_rho'] - multilayer_no_mix['mean_rho']
        print(f"\n完整图上的Scalar Mix效果:")
        print(f"  无Scalar Mix: {multilayer_no_mix['mean_rho']:.4f} ± {multilayer_no_mix['std_rho']:.4f}")
        print(f"  有Scalar Mix: {multilayer_with_mix['mean_rho']:.4f} ± {multilayer_with_mix['std_rho']:.4f}")
        print(f"  提升: {improvement:+.4f} ({improvement/multilayer_no_mix['mean_rho']*100:+.2f}%)")

    print("="*80)


def analyze_sparsity_effect(all_results):
    """分析稀疏性的效果"""
    print("\n" + "="*80)
    print("稀疏性效果分析")
    print("="*80)

    # 比较单层ESM2：完整图 vs TopK
    single_full = next((r for r in all_results if r['name'] == '单层ESM2 + 完整图'), None)

    if single_full:
        print(f"\n基线（单层ESM2 + 完整图）: {single_full['mean_rho']:.4f}")
        print("\nTop-K稀疏图效果:")

        for k in [8, 12, 16, 24]:
            topk_result = next((r for r in all_results if f'单层ESM2 + TopK={k}' == r['name']), None)
            if topk_result:
                diff = topk_result['mean_rho'] - single_full['mean_rho']
                print(f"  K={k:2d}: {topk_result['mean_rho']:.4f} ({diff:+.4f}, {diff/single_full['mean_rho']*100:+.2f}%)")

    print("="*80)


def main():
    """主函数"""
    results_base = Path('results/optimized_experiments')

    # 检查是否有足够的结果
    completed_experiments = list(results_base.glob('*/results.json'))

    if len(completed_experiments) == 0:
        print("错误: 没有找到任何完成的实验结果")
        print("请等待实验完成后再运行此脚本")
        return

    print(f"找到 {len(completed_experiments)} 个完成的实验\n")

    # 加载所有结果
    all_results = load_all_results(results_base)

    if len(all_results) == 0:
        print("错误: 无法加载任何实验结果")
        return

    # 打印汇总表
    summary_df = print_summary_table(all_results)

    # 分析Scalar Mix效果
    analyze_scalar_mix_effect(all_results)

    # 分析稀疏性效果
    analyze_sparsity_effect(all_results)

    # 创建可视化图表
    print("\n" + "="*80)
    print("生成可视化图表...")
    print("="*80)

    create_comparison_plots(all_results, results_base / 'analysis')

    # 保存汇总CSV
    csv_path = results_base / 'all_experiments_summary.csv'
    summary_df.to_csv(csv_path, index=False)
    print(f"\n已保存汇总CSV: {csv_path}")

    print("\n✓ 分析完成！")
    print(f"  结果保存在: {results_base / 'analysis'}/")


if __name__ == '__main__':
    main()
