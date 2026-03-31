#!/usr/bin/env python3
"""
对比序列模型与baseline（ESM2_Single+NN，mean pooling）
"""
import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    print("=" * 70)
    print("序列模型 vs Baseline 对比")
    print("=" * 70)

    # 加载新模型结果
    results_dir = Path('results')

    with open(results_dir / 'BiGRU_Attention_results.json', 'r') as f:
        bigru_results = json.load(f)

    with open(results_dir / 'TCN_Attention_results.json', 'r') as f:
        tcn_results = json.load(f)

    # Baseline结果（从Systematic_Experiments获取）
    baseline_results = {
        'model_name': 'ESM2_Single + NN (Mean Pooling)',
        'summary': {
            'train_mean': 0.739,  # 从之前的实验结果
            'train_std': 0.046,
            'val_mean': 0.262,
            'val_std': 0.300
        }
    }

    # 创建对比表
    comparison = pd.DataFrame([
        {
            'Model': 'Baseline: ESM2+NN (Mean Pooling)',
            'Architecture': 'Mean Pooling → MLP',
            'Parameters': '~378K',
            'Train Spearman': f"{baseline_results['summary']['train_mean']:.3f} ± {baseline_results['summary']['train_std']:.3f}",
            'Val Spearman': f"{baseline_results['summary']['val_mean']:.3f} ± {baseline_results['summary']['val_std']:.3f}",
            'Val Mean': baseline_results['summary']['val_mean']
        },
        {
            'Model': 'BiGRU + Attention Pooling',
            'Architecture': 'Linear → BiGRU → Attention → MLP',
            'Parameters': '378,882',
            'Train Spearman': f"{bigru_results['summary']['train_mean']:.3f} ± {bigru_results['summary']['train_std']:.3f}",
            'Val Spearman': f"{bigru_results['summary']['val_mean']:.3f} ± {bigru_results['summary']['val_std']:.3f}",
            'Val Mean': bigru_results['summary']['val_mean']
        },
        {
            'Model': 'TCN + Attention Pooling',
            'Architecture': 'Linear → TCN → Attention → MLP',
            'Parameters': '369,538',
            'Train Spearman': f"{tcn_results['summary']['train_mean']:.3f} ± {tcn_results['summary']['train_std']:.3f}",
            'Val Spearman': f"{tcn_results['summary']['val_mean']:.3f} ± {tcn_results['summary']['val_std']:.3f}",
            'Val Mean': tcn_results['summary']['val_mean']
        }
    ])

    # 按验证集Spearman排序
    comparison = comparison.sort_values('Val Mean', ascending=False)

    print("\n=== 模型对比 ===")
    print(comparison[['Model', 'Architecture', 'Train Spearman', 'Val Spearman']].to_string(index=False))

    # 保存对比结果
    comparison[['Model', 'Architecture', 'Parameters', 'Train Spearman', 'Val Spearman']].to_csv(
        results_dir / 'baseline_comparison.csv', index=False
    )

    # 绘制对比图
    fig, ax = plt.subplots(figsize=(10, 6))

    models = ['Baseline\n(Mean Pool)', 'BiGRU\n(Attention)', 'TCN\n(Attention)']
    val_means = [
        baseline_results['summary']['val_mean'],
        bigru_results['summary']['val_mean'],
        tcn_results['summary']['val_mean']
    ]
    val_stds = [
        baseline_results['summary']['val_std'],
        bigru_results['summary']['val_std'],
        tcn_results['summary']['val_std']
    ]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    bars = ax.bar(models, val_means, yerr=val_stds, capsize=10, color=colors, alpha=0.7)

    ax.set_ylabel('Spearman Correlation', fontsize=12)
    ax.set_title('Sequence Models vs Baseline (Validation Set)', fontsize=14, fontweight='bold')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')

    # 添加数值标签
    for bar, mean, std in zip(bars, val_means, val_stds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.3f}\n±{std:.3f}',
                ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(results_dir / 'baseline_comparison.png', dpi=150)
    plt.close()

    print(f"\n对比结果已保存到 {results_dir}/baseline_comparison.csv")
    print(f"对比图表已保存到 {results_dir}/baseline_comparison.png")

    # 分析结论
    print("\n" + "=" * 70)
    print("结论分析")
    print("=" * 70)

    best_val = max(val_means)
    best_model_idx = val_means.index(best_val)
    best_model = models[best_model_idx]

    print(f"\n1. 最佳模型: {best_model} (验证集 Spearman = {best_val:.3f})")

    print("\n2. 主要发现:")
    print(f"   - Baseline (Mean Pooling):  验证集 Spearman = {baseline_results['summary']['val_mean']:.3f} ± {baseline_results['summary']['val_std']:.3f}")
    print(f"   - BiGRU + Attention:        验证集 Spearman = {bigru_results['summary']['val_mean']:.3f} ± {bigru_results['summary']['val_std']:.3f}")
    print(f"   - TCN + Attention:          验证集 Spearman = {tcn_results['summary']['val_mean']:.3f} ± {tcn_results['summary']['val_std']:.3f}")

    # 计算改进
    baseline_val = baseline_results['summary']['val_mean']
    bigru_val = bigru_results['summary']['val_mean']
    tcn_val = tcn_results['summary']['val_mean']

    print("\n3. 相对Baseline的改进:")
    print(f"   - BiGRU: {bigru_val - baseline_val:+.3f} ({(bigru_val - baseline_val) / abs(baseline_val) * 100:+.1f}%)")
    print(f"   - TCN:   {tcn_val - baseline_val:+.3f} ({(tcn_val - baseline_val) / abs(baseline_val) * 100:+.1f}%)")

    print("\n4. 分析:")
    if abs(tcn_val - baseline_val) < 0.05:
        print("   - TCN+Attention与Baseline性能几乎相同")
    elif tcn_val > baseline_val:
        print("   - TCN+Attention略优于Baseline")
    else:
        print("   - TCN+Attention略差于Baseline")

    if abs(bigru_val - baseline_val) < 0.05:
        print("   - BiGRU+Attention与Baseline性能几乎相同")
    elif bigru_val > baseline_val:
        print("   - BiGRU+Attention略优于Baseline")
    else:
        print("   - BiGRU+Attention表现不如Baseline")

    print("\n5. 可能原因:")
    print("   - 样本量太小（36个），序列模型无法充分学习")
    print("   - 序列建模+注意力池化的额外复杂度没有带来收益")
    print("   - 简单的mean pooling已经足够提取全局信息")
    print("   - 过拟合问题仍然严重（训练集 >> 验证集）")

    print("\n6. 建议:")
    print("   - 在当前数据规模下，使用简单的mean pooling + NN即可")
    print("   - 序列模型的优势需要更多数据才能体现")
    print("   - 考虑使用预训练的ESM2 embeddings作为固定特征")

    print("\n" + "=" * 70)
    print("对比完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
