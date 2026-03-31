#!/usr/bin/env python3
"""准备所有特征文件用于系统化实验"""
import numpy as np
import pandas as pd
from pathlib import Path
import shutil


def main():
    print("=" * 70)
    print("准备所有特征文件")
    print("=" * 70)

    base_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment')
    output_dir = base_dir / 'Systematic_Experiments' / 'features'
    output_dir.mkdir(exist_ok=True)

    # 1. AF3 Features
    print("\n=== 准备 AF3 Features ===")
    af3_single = pd.read_csv(base_dir / 'Pair_Features' / 'NTD_single_embeddings.csv', index_col=0)
    af3_pair = pd.read_csv(base_dir / 'Pair_Features' / 'NTD_pair_embeddings.csv', index_col=0)
    af3_combined = pd.read_csv(base_dir / 'Pair_Features' / 'NTD_single_pair_combined.csv', index_col=0)

    af3_single.to_csv(output_dir / 'af3_single.csv')
    af3_pair.to_csv(output_dir / 'af3_pair.csv')
    af3_combined.to_csv(output_dir / 'af3_combined.csv')

    print(f"  AF3 Single:   {af3_single.shape}")
    print(f"  AF3 Pair:     {af3_pair.shape}")
    print(f"  AF3 Combined: {af3_combined.shape}")

    # 2. ESM2 Features
    print("\n=== 准备 ESM2 Features ===")
    esm2_raw = pd.read_csv(base_dir / 'combined_AF3_ESM2' / 'NTD_36_sequences_esm2_t33_650M_UR50D.csv')

    # ESM2 格式转换
    esm2_single = esm2_raw.iloc[:, 1:].set_index(esm2_raw.iloc[:, 0])  # 第一列是name

    # 确保索引一致
    esm2_single.index = af3_single.index
    esm2_single.to_csv(output_dir / 'esm2_single.csv')

    print(f"  ESM2 Single:  {esm2_single.shape}")
    print(f"  (ESM2 没有 pair embeddings)")

    # 3. AF3+ESM2 Combined Features
    print("\n=== 准备 AF3+ESM2 Combined Features ===")

    # 方案1: AF3_single + ESM2_single
    af3_esm2_single = pd.concat([af3_single, esm2_single], axis=1)
    af3_esm2_single.to_csv(output_dir / 'af3_esm2_single.csv')
    print(f"  AF3_single + ESM2_single: {af3_esm2_single.shape}")

    # 方案2: AF3_combined (single+pair) + ESM2_single
    af3_esm2_combined = pd.concat([af3_combined, esm2_single], axis=1)
    af3_esm2_combined.to_csv(output_dir / 'af3_esm2_combined.csv')
    print(f"  AF3_combined + ESM2_single: {af3_esm2_combined.shape}")

    # 4. 活性数据
    activity = pd.read_csv(base_dir / 'NTD_activity.csv').set_index('Name')
    activity = activity.loc[af3_single.index]
    activity.to_csv(output_dir / 'activity.csv')
    print(f"\n活性数据: {activity.shape}")

    print("\n" + "=" * 70)
    print("所有特征文件已保存到:")
    print(f"  {output_dir}")
    print("=" * 70)

    print("\n特征文件清单:")
    print("  1. af3_single.csv         (36, 384)  - AF3 single embeddings")
    print("  2. af3_pair.csv           (36, 256)  - AF3 pair embeddings")
    print("  3. af3_combined.csv       (36, 640)  - AF3 single+pair")
    print("  4. esm2_single.csv        (36, 1280) - ESM2 embeddings")
    print("  5. af3_esm2_single.csv    (36, 1664) - AF3_single + ESM2")
    print("  6. af3_esm2_combined.csv  (36, 1920) - AF3_combined + ESM2")
    print("  7. activity.csv           (36, 3)    - 活性数据")


if __name__ == "__main__":
    main()
