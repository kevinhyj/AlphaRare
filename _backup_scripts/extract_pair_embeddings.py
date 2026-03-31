#!/usr/bin/env python3
"""提取36个训练样本的 single + pair embeddings"""
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def extract_embeddings_from_npz(npz_path):
    """
    从NPZ文件提取embeddings

    Returns:
        single_features: (384,) - mean pooling of single_embeddings
        pair_features: (256,) - aggregated pair_embeddings (mean + max)
    """
    data = np.load(npz_path)

    # 提取 single embeddings
    single_emb = data['single_embeddings']  # (seq_len, 384)
    single_features = np.mean(single_emb, axis=0)  # (384,) - mean pooling

    # 提取 pair embeddings
    pair_emb = data['pair_embeddings']  # (seq_len, seq_len, 128)

    # 聚合 pair embeddings - 多种策略
    # 1. 对空间维度取平均和最大值
    pair_mean = np.mean(pair_emb, axis=(0, 1))  # (128,) - 全局平均
    pair_max = np.max(pair_emb, axis=(0, 1))    # (128,) - 全局最大

    # 拼接成 pair 特征
    pair_features = np.concatenate([pair_mean, pair_max])  # (256,)

    return single_features, pair_features


def main():
    print("=" * 70)
    print("提取36个训练样本的 single + pair embeddings")
    print("=" * 70)

    # 加载训练样本名称
    activity_df = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/NTD_activity.csv')
    sample_names = activity_df['Name'].tolist()

    print(f"\n训练样本数量: {len(sample_names)}")
    print(f"前5个样本: {sample_names[:5]}")

    # NPZ文件目录
    npz_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')

    # 存储结果
    single_embeddings = {}
    pair_embeddings = {}
    missing_samples = []

    print(f"\n开始提取embeddings...")

    for sample_name in tqdm(sample_names, desc="Processing"):
        # 构建NPZ文件名
        npz_filename = f"{sample_name}_monomer_seed-1_embeddings.npz"
        npz_path = npz_dir / npz_filename

        if not npz_path.exists():
            print(f"警告: 未找到文件 {npz_filename}")
            missing_samples.append(sample_name)
            continue

        try:
            # 提取特征
            single_feat, pair_feat = extract_embeddings_from_npz(npz_path)

            single_embeddings[sample_name] = single_feat
            pair_embeddings[sample_name] = pair_feat

        except Exception as e:
            print(f"错误处理 {sample_name}: {e}")
            missing_samples.append(sample_name)

    print(f"\n成功提取: {len(single_embeddings)} 个样本")
    if missing_samples:
        print(f"缺失样本: {len(missing_samples)}")
        for name in missing_samples:
            print(f"  - {name}")

    # 转换为DataFrame
    single_df = pd.DataFrame.from_dict(single_embeddings, orient='index')
    pair_df = pd.DataFrame.from_dict(pair_embeddings, orient='index')

    # 拼接 single + pair
    combined_df = pd.concat([single_df, pair_df], axis=1)

    print(f"\n特征维度:")
    print(f"  single_embeddings: {single_df.shape} (seq mean pooling)")
    print(f"  pair_embeddings:   {pair_df.shape} (mean + max pooling)")
    print(f"  combined:          {combined_df.shape} (single + pair)")

    # 保存
    output_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Pair_Features')
    output_dir.mkdir(exist_ok=True)

    single_df.to_csv(output_dir / 'NTD_single_embeddings.csv')
    pair_df.to_csv(output_dir / 'NTD_pair_embeddings.csv')
    combined_df.to_csv(output_dir / 'NTD_single_pair_combined.csv')

    print(f"\n已保存到: {output_dir}/")
    print("  - NTD_single_embeddings.csv      (36 × 384)")
    print("  - NTD_pair_embeddings.csv        (36 × 256)")
    print("  - NTD_single_pair_combined.csv   (36 × 640)")

    print("\n" + "=" * 70)
    print("提取完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
