"""
分析36个训练样本在10,874个候选序列预测结果中的排名
按真实活性值从大到小排序
"""
import pandas as pd
import pickle
from pathlib import Path

# 加载训练数据(36个样本)
train_data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl')
with open(train_data_file, 'rb') as f:
    train_data = pickle.load(f)

# 提取训练样本的名称和真实活性值
train_samples = []
for item in train_data:
    train_samples.append({
        'name': item['name'],
        'true_activity': item['label']
    })

train_df = pd.DataFrame(train_samples)

# 加载预测结果
predictions_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/ensemble_5fold_predictions_all.csv')
pred_df = pd.read_csv(predictions_file)

print("=" * 100)
print("36个训练样本在10,874个候选序列中的排名分析")
print("使用Seed 42的5-fold集成模型预测")
print("=" * 100)
print()

print(f"总候选序列数: {len(pred_df)}")
print(f"预测值范围: [{pred_df['predicted_activity'].min():.4f}, {pred_df['predicted_activity'].max():.4f}]")
print(f"预测值均值: {pred_df['predicted_activity'].mean():.4f} ± {pred_df['predicted_activity'].std():.4f}")
print()

# 找到训练样本在预测结果中的排名
results = []
for _, train_sample in train_df.iterrows():
    name = train_sample['name']
    true_activity = train_sample['true_activity']
    
    # 在预测结果中查找
    match = pred_df[pred_df['mutation_id'] == name]
    
    if len(match) > 0:
        row = match.iloc[0]
        rank = row['rank']
        percentile = (rank / len(pred_df)) * 100
        pred_value = row['predicted_activity']
        pred_std = row['prediction_std']
        
        results.append({
            'name': name,
            'true_activity': true_activity,
            'predicted_value': pred_value,
            'prediction_std': pred_std,
            'rank': rank,
            'percentile': percentile
        })

# 按真实活性值从大到小排序
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('true_activity', ascending=False).reset_index(drop=True)

# 输出到文件
output_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/training_samples_ranking_analysis.txt')

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("=" * 120 + "\n")
    f.write("36个训练样本在10,874个候选序列中的排名分析 (按真实活性值从大到小排序)\n")
    f.write("=" * 120 + "\n\n")
    
    f.write(f"总候选序列数: {len(pred_df)}\n")
    f.write(f"预测值范围: [{pred_df['predicted_activity'].min():.4f}, {pred_df['predicted_activity'].max():.4f}]\n")
    f.write(f"预测值均值: {pred_df['predicted_activity'].mean():.4f} ± {pred_df['predicted_activity'].std():.4f}\n\n")
    
    f.write("=" * 120 + "\n")
    f.write("训练样本详细排名\n")
    f.write("=" * 120 + "\n\n")
    
    f.write(f"{'序号':<6} {'蛋白名称':<35} {'真实活性':<12} {'预测值':<12} {'不确定性':<12} {'排名':<8} {'百分位%':<10}\n")
    f.write("-" * 120 + "\n")
    
    for i, row in results_df.iterrows():
        f.write(f"{i+1:<6} {row['name']:<35} {row['true_activity']:<12.4f} "
                f"{row['predicted_value']:<12.4f} {row['prediction_std']:<12.4f} "
                f"{int(row['rank']):<8} {row['percentile']:<10.2f}\n")
    
    # 统计摘要
    f.write("\n" + "=" * 120 + "\n")
    f.write("统计摘要\n")
    f.write("=" * 120 + "\n\n")
    
    ranks = results_df['rank'].values
    percentiles = results_df['percentile'].values
    
    f.write(f"排名统计:\n")
    f.write(f"  最高排名 (最好): {int(ranks.min())}\n")
    f.write(f"  最低排名 (最差): {int(ranks.max())}\n")
    f.write(f"  平均排名: {ranks.mean():.1f}\n")
    f.write(f"  中位数排名: {int(pd.Series(ranks).median())}\n\n")
    
    f.write(f"百分位统计:\n")
    f.write(f"  最好 (Top %): {percentiles.min():.2f}%\n")
    f.write(f"  最差 (Bottom %): {percentiles.max():.2f}%\n")
    f.write(f"  平均: {percentiles.mean():.2f}%\n")
    f.write(f"  中位数: {pd.Series(percentiles).median():.2f}%\n\n")
    
    f.write(f"Top 10%内的训练样本数: {sum(percentiles <= 10)} / {len(results_df)}\n")
    f.write(f"Top 20%内的训练样本数: {sum(percentiles <= 20)} / {len(results_df)}\n")
    f.write(f"Top 30%内的训练样本数: {sum(percentiles <= 30)} / {len(results_df)}\n")
    f.write(f"Top 50%内的训练样本数: {sum(percentiles <= 50)} / {len(results_df)}\n\n")
    
    # 按真实活性分组统计
    f.write("=" * 120 + "\n")
    f.write("按真实活性分组统计\n")
    f.write("=" * 120 + "\n\n")
    
    # 高活性 (>2.5)
    high_activity = results_df[results_df['true_activity'] > 2.5]
    if len(high_activity) > 0:
        f.write(f"高活性样本 (真实活性 > 2.5): {len(high_activity)}个\n")
        f.write(f"  平均排名: {high_activity['rank'].mean():.1f}\n")
        f.write(f"  平均百分位: {high_activity['percentile'].mean():.2f}%\n\n")
    
    # 中等活性 (2.0-2.5)
    mid_activity = results_df[(results_df['true_activity'] >= 2.0) & (results_df['true_activity'] <= 2.5)]
    if len(mid_activity) > 0:
        f.write(f"中等活性样本 (2.0 ≤ 真实活性 ≤ 2.5): {len(mid_activity)}个\n")
        f.write(f"  平均排名: {mid_activity['rank'].mean():.1f}\n")
        f.write(f"  平均百分位: {mid_activity['percentile'].mean():.2f}%\n\n")
    
    # 低活性 (<2.0)
    low_activity = results_df[results_df['true_activity'] < 2.0]
    if len(low_activity) > 0:
        f.write(f"低活性样本 (真实活性 < 2.0): {len(low_activity)}个\n")
        f.write(f"  平均排名: {low_activity['rank'].mean():.1f}\n")
        f.write(f"  平均百分位: {low_activity['percentile'].mean():.2f}%\n\n")

print("✓ 分析完成!")
print(f"✓ 结果已保存到: {output_file}")
print()

# 在终端也显示结果
print("=" * 120)
print("训练样本详细排名 (按真实活性从大到小)")
print("=" * 120)
print()
print(f"{'序号':<6} {'蛋白名称':<35} {'真实活性':<12} {'预测值':<12} {'不确定性':<12} {'排名':<8} {'百分位%':<10}")
print("-" * 120)
for i, row in results_df.iterrows():
    print(f"{i+1:<6} {row['name']:<35} {row['true_activity']:<12.4f} "
          f"{row['predicted_value']:<12.4f} {row['prediction_std']:<12.4f} "
          f"{int(row['rank']):<8} {row['percentile']:<10.2f}")

print()
print("=" * 120)
print("统计摘要")
print("=" * 120)
print(f"排名: 最好={int(ranks.min())}, 最差={int(ranks.max())}, 平均={ranks.mean():.1f}, 中位数={int(pd.Series(ranks).median())}")
print(f"百分位: 最好={percentiles.min():.2f}%, 最差={percentiles.max():.2f}%, 平均={percentiles.mean():.2f}%, 中位数={pd.Series(percentiles).median():.2f}%")
print(f"Top 10%内: {sum(percentiles <= 10)}/{len(results_df)} 样本")
print(f"Top 20%内: {sum(percentiles <= 20)}/{len(results_df)} 样本")
print(f"Top 30%内: {sum(percentiles <= 30)}/{len(results_df)} 样本")
print(f"Top 50%内: {sum(percentiles <= 50)}/{len(results_df)} 样本")

