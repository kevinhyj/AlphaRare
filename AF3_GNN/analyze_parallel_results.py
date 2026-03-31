"""
分析GPU并行训练的三个配置结果
"""
import pickle
import numpy as np
from pathlib import Path

print("=" * 80)
print("GPU并行训练结果分析")
print("=" * 80)
print()

# 三个配置
configs = [
    {'id': 1, 'mse_weight': 0.4, 'ranking_weight': 0.6,
     'dir': 'results/seed42_hybrid_mse4rank6_topk8'},
    {'id': 2, 'mse_weight': 0.5, 'ranking_weight': 0.5,
     'dir': 'results/seed42_hybrid_mse5rank5_topk8'},
    {'id': 3, 'mse_weight': 0.6, 'ranking_weight': 0.4,
     'dir': 'results/seed42_hybrid_mse6rank4_topk8'},
]

results = []

# 加载每个配置的结果
for cfg in configs:
    summary_file = Path(cfg['dir']) / 'training_summary.pkl'

    if not summary_file.exists():
        print(f"⚠ Config {cfg['id']} 训练尚未完成 (缺少 {summary_file})")
        continue

    with open(summary_file, 'rb') as f:
        summary = pickle.load(f)

    results.append({
        'config': cfg,
        'summary': summary
    })

if not results:
    print("没有完成的训练配置。请等待训练完成。")
    exit(0)

print(f"已完成的配置数: {len(results)}/3")
print()

# 显示详细结果
print("=" * 80)
print("各配置详细结果")
print("=" * 80)
print()

for r in results:
    cfg = r['config']
    summary = r['summary']

    print(f"Config {cfg['id']}: MSE={cfg['mse_weight']}, Ranking={cfg['ranking_weight']}")
    print(f"  输出目录: {cfg['dir']}")
    print()

    print("  各Fold Spearman:")
    for i, rho in enumerate(summary['fold_spearman'], 1):
        print(f"    Fold {i}: {rho:.4f}")

    print(f"\n  平均 Spearman: {summary['mean_spearman']:.4f} ± {summary['std_spearman']:.4f}")

    if 'fold_ranges' in summary:
        print(f"  平均预测范围: {summary['mean_range']:.3f}")

    print()

# 对比分析
print("=" * 80)
print("配置对比")
print("=" * 80)
print()

print(f"{'配置':<10} {'MSE权重':<10} {'Rank权重':<10} {'Spearman':<20} {'预测范围':<12}")
print("-" * 80)

for r in results:
    cfg = r['config']
    summary = r['summary']

    range_str = f"{summary['mean_range']:.3f}" if 'mean_range' in summary else "N/A"

    print(f"Config {cfg['id']:<3} "
          f"{cfg['mse_weight']:<10.1f} "
          f"{cfg['ranking_weight']:<10.1f} "
          f"{summary['mean_spearman']:.4f}±{summary['std_spearman']:.4f}   "
          f"{range_str:<12}")

print()

# 找出最佳配置
best_config = max(results, key=lambda x: x['summary']['mean_spearman'])
print(f"🏆 最佳配置: Config {best_config['config']['id']}")
print(f"   MSE权重: {best_config['config']['mse_weight']}")
print(f"   Ranking权重: {best_config['config']['ranking_weight']}")
print(f"   Spearman: {best_config['summary']['mean_spearman']:.4f}")
if 'mean_range' in best_config['summary']:
    print(f"   预测范围: {best_config['summary']['mean_range']:.3f}")

print()

# 与原MSE模型对比
print("=" * 80)
print("与原MSE Loss模型对比")
print("=" * 80)
print()

original_mse_rho = 0.5976
original_mse_range = 0.034

print(f"原MSE模型:")
print(f"  Spearman: {original_mse_rho:.4f}")
print(f"  预测范围: {original_mse_range:.3f}")
print()

for r in results:
    cfg = r['config']
    summary = r['summary']

    spearman_diff = summary['mean_spearman'] - original_mse_rho

    if 'mean_range' in summary:
        range_improvement = summary['mean_range'] / original_mse_range
        print(f"Config {cfg['id']}: Spearman {spearman_diff:+.4f}, 范围扩大 {range_improvement:.1f}x")
    else:
        print(f"Config {cfg['id']}: Spearman {spearman_diff:+.4f}")

print()
print("=" * 80)
