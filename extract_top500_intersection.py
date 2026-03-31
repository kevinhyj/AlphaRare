#!/usr/bin/env python3
"""
提取AF3 Single和Combined模型预测值最高的500个新序列，
排除训练样本后取交集，输出带有两个模型打分的CSV文件
"""

import pandas as pd
import numpy as np

# 读取预测结果
af3_pred = pd.read_csv('Candidates_Prediction/with_receptor_af3_single_only_seed456_predictions.csv')
combined_pred = pd.read_csv('Candidates_Prediction/with_receptor_esm2_af3_combined_seed42_predictions.csv')

# 读取训练样本
training_samples = pd.read_csv('NTD_activity.csv')
training_names = set(training_samples['Name'].values)

print(f"总候选数: {len(af3_pred)}")
print(f"训练样本数: {len(training_names)}")

# 排除训练样本
af3_new = af3_pred[~af3_pred['name'].isin(training_names)].copy()
combined_new = combined_pred[~combined_pred['name'].isin(training_names)].copy()

print(f"AF3新序列数: {len(af3_new)}")
print(f"Combined新序列数: {len(combined_new)}")

# 按预测值降序排序，取前500
af3_top500 = af3_new.nlargest(500, 'predicted_sensing_fold')
combined_top500 = combined_new.nlargest(500, 'predicted_sensing_fold')

print(f"\nAF3 Top500 预测值范围: {af3_top500['predicted_sensing_fold'].min():.4f} ~ {af3_top500['predicted_sensing_fold'].max():.4f}")
print(f"Combined Top500 预测值范围: {combined_top500['predicted_sensing_fold'].min():.4f} ~ {combined_top500['predicted_sensing_fold'].max():.4f}")

# 取交集
af3_top500_names = set(af3_top500['name'].values)
combined_top500_names = set(combined_top500['name'].values)
intersection_names = af3_top500_names & combined_top500_names

print(f"\n交集数量: {len(intersection_names)}")

# 构建交集数据
intersection_data = []
for name in intersection_names:
    af3_row = af3_top500[af3_top500['name'] == name].iloc[0]
    combined_row = combined_top500[combined_top500['name'] == name].iloc[0]

    intersection_data.append({
        'name': name,
        'af3_predicted': af3_row['predicted_sensing_fold'],
        'af3_std': af3_row['prediction_std'],
        'af3_rank': af3_row['rank'],
        'combined_predicted': combined_row['predicted_sensing_fold'],
        'combined_std': combined_row['prediction_std'],
        'combined_rank': combined_row['rank'],
        'mean_predicted': (af3_row['predicted_sensing_fold'] + combined_row['predicted_sensing_fold']) / 2
    })

# 转为DataFrame并按平均预测值排序
result_df = pd.DataFrame(intersection_data)
result_df = result_df.sort_values('mean_predicted', ascending=False)

# 保存结果
output_file = 'Candidates_Prediction/top500_intersection.csv'
result_df.to_csv(output_file, index=False)

print(f"\n已保存到: {output_file}")
print(f"\n前10个交集样本:")
print(result_df[['name', 'af3_predicted', 'combined_predicted', 'mean_predicted']].head(10).to_string(index=False))

# 统计信息
print(f"\n=== 统计信息 ===")
print(f"交集样本数: {len(result_df)}")
print(f"AF3预测均值: {result_df['af3_predicted'].mean():.4f} ± {result_df['af3_predicted'].std():.4f}")
print(f"Combined预测均值: {result_df['combined_predicted'].mean():.4f} ± {result_df['combined_predicted'].std():.4f}")
print(f"平均预测值范围: {result_df['mean_predicted'].min():.4f} ~ {result_df['mean_predicted'].max():.4f}")

# AF3和Combined排名范围
print(f"\nAF3排名范围: [{result_df['af3_rank'].min()}, {result_df['af3_rank'].max()}]")
print(f"Combined排名范围: [{result_df['combined_rank'].min()}, {result_df['combined_rank'].max()}]")
