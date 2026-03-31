"""
分析混合损失训练结果
"""
import pickle
from pathlib import Path

# 加载训练摘要
summary_file = Path('results/seed42_hybrid_loss_topk8/training_summary.pkl')
with open(summary_file, 'rb') as f:
    summary = pickle.load(f)

print("=" * 80)
print("混合损失训练结果分析")
print("=" * 80)
print()

# Spearman相关
print("Spearman相关系数:")
for i, rho in enumerate(summary['fold_spearman'], 1):
    star = " ⭐" if rho > 0.7 else ""
    print(f"  Fold {i}: {rho:.4f}{star}")

print(f"\n  平均: {summary['mean_spearman']:.4f} ± {summary['std_spearman']:.4f}")
print()

# 对比原MSE模型
print("=" * 80)
print("与原MSE Loss模型对比")
print("=" * 80)
print()

original_mse_rho = 0.5976
original_mse_std = 0.1872

print(f"原MSE Loss模型:")
print(f"  平均Spearman: {original_mse_rho:.4f} ± {original_mse_std:.4f}")
print()

print(f"混合Loss模型:")
print(f"  平均Spearman: {summary['mean_spearman']:.4f} ± {summary['std_spearman']:.4f}")
print()

diff = summary['mean_spearman'] - original_mse_rho
print(f"差异: {diff:+.4f}")

if diff >= 0:
    print(f"  ✓ Spearman相关{'持平' if abs(diff) < 0.02 else '提升'}")
else:
    print(f"  ⚠ Spearman相关下降 {diff:.4f}")

print()

# 损失函数配置
print("=" * 80)
print("损失函数配置")
print("=" * 80)
print()
for key, value in summary['loss_config'].items():
    print(f"  {key}: {value}")

print()

# 从日志中提取预测范围信息
print("=" * 80)
print("预测值范围分析 (需查看日志)")
print("=" * 80)
print()
print("请运行:")
print("  grep 'Val Rho.*Range=' train_hybrid_loss.log | tail -5")
print()
print("观察验证集预测范围是否>1.0")
print("原MSE模型预测范围: 0.034")
print("目标: >1.0 (扩大30倍以上)")

