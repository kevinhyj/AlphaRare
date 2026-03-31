#!/usr/bin/env python3
"""提取10874个候选序列的AF3 embeddings并使用AF3_CV模型预测活性"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from pathlib import Path


class AF3NN(nn.Module):
    """AF3模型架构(与训练时一致)"""
    def __init__(self, input_dim=384, hidden_dims=[256, 128, 64]):
        super(AF3NN, self).__init__()
        layers = []

        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def extract_af3_embeddings(npz_dir):
    """从npz文件中提取AF3 embeddings"""
    print(f"开始提取AF3 embeddings from {npz_dir}")

    npz_files = sorted(Path(npz_dir).glob("*.npz"))
    print(f"找到 {len(npz_files)} 个.npz文件")

    embeddings_dict = {}

    for npz_file in tqdm(npz_files, desc="提取embeddings"):
        # 从文件名提取序列名称
        # 例如: 100_81_7cr5yellow_ala18_monomer_seed-1_embeddings.npz
        file_stem = npz_file.stem  # 去掉.npz
        # 移除 _monomer_seed-1_embeddings 后缀
        seq_name = file_stem.replace('_monomer_seed-1_embeddings', '')

        try:
            # 加载npz文件
            data = np.load(npz_file)

            # 提取single_embeddings并进行mean pooling
            if 'single_embeddings' in data:
                single_emb = data['single_embeddings']  # shape: (seq_len, 384)
                # Mean pooling across sequence length
                mean_emb = np.mean(single_emb, axis=0)  # shape: (384,)
                embeddings_dict[seq_name] = mean_emb
            else:
                print(f"警告: {npz_file.name} 没有'single_embeddings'键")

        except Exception as e:
            print(f"错误处理文件 {npz_file.name}: {e}")
            continue

    print(f"成功提取 {len(embeddings_dict)} 个embeddings")

    # 转换为DataFrame
    embeddings_df = pd.DataFrame.from_dict(embeddings_dict, orient='index')

    return embeddings_df


def predict_activity(model_path, embeddings_df):
    """使用训练好的模型预测活性"""
    print(f"\n加载模型: {model_path}")

    # 加载模型
    model = torch.load(model_path, map_location='cpu', weights_only=False)
    model.eval()

    print(f"模型输入维度: 384")
    print(f"Embeddings shape: {embeddings_df.shape}")

    # 准备数据
    X = torch.FloatTensor(embeddings_df.values)

    # 预测
    print("开始预测...")
    with torch.no_grad():
        predictions = model(X).numpy().flatten()

    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'Name': embeddings_df.index,
        'Predicted_sensing_fold': predictions
    })

    # 按预测值降序排序
    results_df = results_df.sort_values('Predicted_sensing_fold', ascending=False)
    results_df['Rank'] = range(1, len(results_df) + 1)

    return results_df


def analyze_known_molecules(predictions_df, known_molecules_file):
    """分析36个已知分子在预测中的排名"""
    print(f"\n=== 分析已知分子排名 ===")

    # 加载已知分子
    known_df = pd.read_csv(known_molecules_file)
    known_names = set(known_df['Name'].values)

    print(f"已知分子数量: {len(known_names)}")

    # 在预测结果中查找已知分子
    known_predictions = predictions_df[predictions_df['Name'].isin(known_names)].copy()

    print(f"\n在预测结果中找到的已知分子: {len(known_predictions)}")

    if len(known_predictions) > 0:
        # 合并真实活性值
        known_predictions = known_predictions.merge(
            known_df[['Name', 'sensing_fold']],
            on='Name',
            how='left'
        )

        print(f"\n已知分子的排名统计:")
        print(f"  最高排名: {known_predictions['Rank'].min()}")
        print(f"  最低排名: {known_predictions['Rank'].max()}")
        print(f"  平均排名: {known_predictions['Rank'].mean():.1f}")
        print(f"  中位数排名: {known_predictions['Rank'].median():.1f}")

        # Top 100中的已知分子数量
        top_100 = known_predictions[known_predictions['Rank'] <= 100]
        top_500 = known_predictions[known_predictions['Rank'] <= 500]
        top_1000 = known_predictions[known_predictions['Rank'] <= 1000]

        print(f"\n富集分析:")
        print(f"  Top 100中的已知分子: {len(top_100)} ({len(top_100)/36*100:.1f}%)")
        print(f"  Top 500中的已知分子: {len(top_500)} ({len(top_500)/36*100:.1f}%)")
        print(f"  Top 1000中的已知分子: {len(top_1000)} ({len(top_1000)/36*100:.1f}%)")

        # 显示排名最高的10个已知分子
        print(f"\n排名最高的10个已知分子:")
        print(known_predictions.head(10)[['Rank', 'Name', 'Predicted_sensing_fold', 'sensing_fold']].to_string(index=False))

        return known_predictions
    else:
        print("警告: 未找到任何已知分子!")
        return None


def main():
    print("=" * 70)
    print("使用AF3_CV模型预测10874个候选序列的活性")
    print("=" * 70)

    # 路径配置
    npz_dir = "/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer"
    model_path = "AF3_CV/ntd_af3_cv_model_full.pth"
    known_molecules_file = "NTD_activity.csv"

    # 1. 提取embeddings
    print("\n步骤 1: 提取AF3 embeddings")
    embeddings_df = extract_af3_embeddings(npz_dir)

    # 保存embeddings
    embeddings_csv = "candidates_10874_af3_embeddings.csv"
    embeddings_df.to_csv(embeddings_csv)
    print(f"Embeddings已保存: {embeddings_csv}")

    # 2. 预测活性
    print("\n步骤 2: 使用AF3_CV模型预测活性")
    predictions_df = predict_activity(model_path, embeddings_df)

    # 保存预测结果
    predictions_csv = "candidates_10874_predictions.csv"
    predictions_df.to_csv(predictions_csv, index=False)
    print(f"\n预测结果已保存: {predictions_csv}")

    # 3. 分析已知分子排名
    print("\n步骤 3: 分析36个已知分子的排名")
    known_predictions = analyze_known_molecules(predictions_df, known_molecules_file)

    if known_predictions is not None:
        # 保存已知分子的详细排名
        known_csv = "known_molecules_rankings.csv"
        known_predictions.to_csv(known_csv, index=False)
        print(f"\n已知分子排名已保存: {known_csv}")

    # 4. 总结
    print("\n" + "=" * 70)
    print("预测完成!")
    print("=" * 70)
    print(f"\n总结:")
    print(f"  - 候选序列数量: {len(predictions_df)}")
    print(f"  - 预测值范围: [{predictions_df['Predicted_sensing_fold'].min():.3f}, {predictions_df['Predicted_sensing_fold'].max():.3f}]")
    print(f"  - Top 10候选序列:")
    print(predictions_df.head(10)[['Rank', 'Name', 'Predicted_sensing_fold']].to_string(index=False))


if __name__ == "__main__":
    main()
