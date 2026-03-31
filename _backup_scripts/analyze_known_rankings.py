#!/usr/bin/env python3
"""分析36个训练分子在10874个候选中的排名分布"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
print("加载数据...")
predictions = pd.read_csv('../Candidates_Prediction/candidates_10874_predictions.csv')
known_rankings = pd.read_csv('../Candidates_Prediction/known_molecules_rankings.csv')
activity_data = pd.read_csv('../NTD_activity.csv')

print(f"候选分子总数: {len(predictions)}")
print(f"训练集分子数: {len(known_rankings)}")

# sensing_fold已经在known_rankings中了
# known_rankings = known_rankings.merge(
#     activity_data[['Name', 'sensing_fold']],
#     on='Name',
#     how='left'
# )

print("\n" + "="*70)
print("训练分子排名统计")
print("="*70)
print(f"最高排名: {known_rankings['Rank'].min()}")
print(f"最低排名: {known_rankings['Rank'].max()}")
print(f"平均排名: {known_rankings['Rank'].mean():.1f}")
print(f"中位数排名: {known_rankings['Rank'].median():.1f}")

# 排名分布
print(f"\n排名分布:")
print(f"  Top 100:  {len(known_rankings[known_rankings['Rank'] <= 100])} / 36 ({len(known_rankings[known_rankings['Rank'] <= 100])/36*100:.1f}%)")
print(f"  Top 500:  {len(known_rankings[known_rankings['Rank'] <= 500])} / 36 ({len(known_rankings[known_rankings['Rank'] <= 500])/36*100:.1f}%)")
print(f"  Top 1000: {len(known_rankings[known_rankings['Rank'] <= 1000])} / 36 ({len(known_rankings[known_rankings['Rank'] <= 1000])/36*100:.1f}%)")
print(f"  Top 2000: {len(known_rankings[known_rankings['Rank'] <= 2000])} / 36 ({len(known_rankings[known_rankings['Rank'] <= 2000])/36*100:.1f}%)")
print(f"  Top 5000: {len(known_rankings[known_rankings['Rank'] <= 5000])} / 36 ({len(known_rankings[known_rankings['Rank'] <= 5000])/36*100:.1f}%)")

# 按真实活性分层分析
print(f"\n按真实活性分层分析:")
high_activity = known_rankings[known_rankings['sensing_fold'] >= 2.0]
med_activity = known_rankings[(known_rankings['sensing_fold'] >= 1.0) & (known_rankings['sensing_fold'] < 2.0)]
low_activity = known_rankings[known_rankings['sensing_fold'] < 1.0]

print(f"  高活性(>=2.0): {len(high_activity)}个, 平均排名 {high_activity['Rank'].mean():.1f}")
print(f"  中活性(1.0-2.0): {len(med_activity)}个, 平均排名 {med_activity['Rank'].mean():.1f}")
print(f"  低活性(<1.0): {len(low_activity)}个, 平均排名 {low_activity['Rank'].mean():.1f}")

# 创建可视化
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. 排名分布直方图
ax1 = axes[0, 0]
ax1.hist(known_rankings['Rank'], bins=50, edgecolor='black', alpha=0.7)
ax1.axvline(known_rankings['Rank'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {known_rankings["Rank"].mean():.0f}')
ax1.axvline(known_rankings['Rank'].median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {known_rankings["Rank"].median():.0f}')
ax1.set_xlabel('Ranking Position', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.set_title('Distribution of Training Molecules in Candidate Pool', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. 真实活性 vs 预测排名
ax2 = axes[0, 1]
scatter = ax2.scatter(known_rankings['sensing_fold'], known_rankings['Rank'],
                     c=known_rankings['sensing_fold'], cmap='RdYlGn', s=100, alpha=0.6, edgecolors='black')
ax2.set_xlabel('True Activity (sensing fold)', fontsize=12)
ax2.set_ylabel('Predicted Ranking', fontsize=12)
ax2.set_title('True Activity vs Predicted Ranking', fontsize=14, fontweight='bold')
ax2.invert_yaxis()  # 排名1在顶部
plt.colorbar(scatter, ax=ax2, label='True Activity')
ax2.grid(True, alpha=0.3)

# 添加趋势线
z = np.polyfit(known_rankings['sensing_fold'], known_rankings['Rank'], 1)
p = np.poly1d(z)
x_line = np.linspace(known_rankings['sensing_fold'].min(), known_rankings['sensing_fold'].max(), 100)
ax2.plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8, label='Trend')
ax2.legend()

# 3. 预测值 vs 真实活性
ax3 = axes[1, 0]
ax3.scatter(known_rankings['sensing_fold'], known_rankings['Predicted_sensing_fold'],
           s=100, alpha=0.6, edgecolors='black', c='steelblue')
ax3.set_xlabel('True Activity', fontsize=12)
ax3.set_ylabel('Predicted Activity', fontsize=12)
ax3.set_title('Predicted vs True Activity', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)

# 添加对角线
min_val = min(known_rankings['sensing_fold'].min(), known_rankings['Predicted_sensing_fold'].min())
max_val = max(known_rankings['sensing_fold'].max(), known_rankings['Predicted_sensing_fold'].max())
ax3.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.5, label='Perfect Prediction')
ax3.legend()

# 计算Spearman相关系数
from scipy.stats import spearmanr
rho, pval = spearmanr(known_rankings['sensing_fold'], known_rankings['Predicted_sensing_fold'])
ax3.text(0.05, 0.95, f'Spearman ρ = {rho:.3f}\np-value = {pval:.3e}',
         transform=ax3.transAxes, fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 4. 累积分布
ax4 = axes[1, 1]
ranks_sorted = np.sort(known_rankings['Rank'])
cumulative = np.arange(1, len(ranks_sorted) + 1) / len(ranks_sorted) * 100

ax4.plot(ranks_sorted, cumulative, linewidth=3, marker='o', markersize=6, alpha=0.7)
ax4.set_xlabel('Ranking Position', fontsize=12)
ax4.set_ylabel('Cumulative Percentage of Training Molecules (%)', fontsize=12)
ax4.set_title('Cumulative Distribution of Training Molecules', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3)

# 添加参考线
ax4.axvline(100, color='red', linestyle='--', alpha=0.5, label='Top 100')
ax4.axvline(500, color='orange', linestyle='--', alpha=0.5, label='Top 500')
ax4.axvline(1000, color='green', linestyle='--', alpha=0.5, label='Top 1000')
ax4.legend()

plt.tight_layout()
plt.savefig('results/known_molecules_ranking_analysis.png', dpi=300, bbox_inches='tight')
print(f"\n可视化结果已保存: results/known_molecules_ranking_analysis.png")

# 显示排名最高和最低的分子
print("\n" + "="*70)
print("排名最高的10个训练分子（模型认为活性最高）:")
print("="*70)
top10 = known_rankings.nsmallest(10, 'Rank')[['Name', 'Rank', 'Predicted_sensing_fold', 'sensing_fold']]
print(top10.to_string(index=False))

print("\n" + "="*70)
print("排名最低的10个训练分子（模型认为活性最低）:")
print("="*70)
bottom10 = known_rankings.nlargest(10, 'Rank')[['Name', 'Rank', 'Predicted_sensing_fold', 'sensing_fold']]
print(bottom10.to_string(index=False))

# 富集度分析
print("\n" + "="*70)
print("富集度分析 (Enrichment Analysis)")
print("="*70)
for top_n in [100, 500, 1000, 2000, 5000]:
    n_known_in_topn = len(known_rankings[known_rankings['Rank'] <= top_n])
    enrichment = (n_known_in_topn / 36) / (top_n / 10874)
    print(f"Top {top_n:4d}: {n_known_in_topn:2d}/36 分子 ({n_known_in_topn/36*100:5.1f}%), 富集度 {enrichment:.2f}x")

print("\n说明:")
print("- 富集度 > 1.0: 训练分子在该区间的比例高于随机期望")
print("- 富集度 = 1.0: 与随机分布相当")
print("- 富集度 < 1.0: 训练分子在该区间的比例低于随机期望")
