#!/usr/bin/env python3
"""检查AF3 NPZ文件中包含哪些数据"""
import numpy as np
from pathlib import Path
import sys

def check_npz_file(npz_path):
    """检查NPZ文件的内容"""
    print(f"检查文件: {npz_path}")
    print("=" * 70)

    try:
        data = np.load(npz_path)

        print(f"\n可用的keys:")
        for key in data.files:
            print(f"  - {key}")

        print(f"\n各数组的shape:")
        for key in data.files:
            arr = data[key]
            print(f"  {key:30s}: {arr.shape} (dtype: {arr.dtype})")

        # 重点检查embeddings
        if 'single_embeddings' in data.files:
            single_emb = data['single_embeddings']
            print(f"\n✓ single_embeddings找到!")
            print(f"  Shape: {single_emb.shape}")
            print(f"  范围: [{single_emb.min():.4f}, {single_emb.max():.4f}]")

        if 'pair_embeddings' in data.files:
            pair_emb = data['pair_embeddings']
            print(f"\n✓ pair_embeddings找到!")
            print(f"  Shape: {pair_emb.shape}")
            print(f"  范围: [{pair_emb.min():.4f}, {pair_emb.max():.4f}]")
            print(f"  内存大小: {pair_emb.nbytes / 1024 / 1024:.2f} MB")
        else:
            print(f"\n✗ pair_embeddings 未找到")
            print("  可能的原因:")
            print("  1. AlphaFold3版本较旧")
            print("  2. 提取时未保存pair embeddings")
            print("  3. key名称不同（如'pair_representation'）")

        # 检查其他可能的pair信息
        possible_pair_keys = ['pair_representation', 'pair_activations',
                             'pair', 'pairwise_embeddings']
        for key in possible_pair_keys:
            if key in data.files:
                print(f"\n✓ 找到可能的pair特征: {key}")
                print(f"  Shape: {data[key].shape}")

    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        npz_file = sys.argv[1]
    else:
        # 尝试找到第一个npz文件
        npz_files = list(Path('.').rglob('*.npz'))
        if npz_files:
            npz_file = str(npz_files[0])
            print(f"未指定文件，使用找到的第一个: {npz_file}\n")
        else:
            print("用法: python check_npz_contents.py <path_to_npz_file>")
            print("\n或者提供NPZ文件所在的目录路径")
            sys.exit(1)

    check_npz_file(npz_file)
