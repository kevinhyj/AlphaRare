#!/usr/bin/env python3
"""检查候选序列的AF3 embedding数据格式"""
import numpy as np
from pathlib import Path

# 检查一个npz文件
npz_files = sorted(Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer').glob('*.npz'))
print(f"找到 {len(npz_files)} 个npz文件")

# 检查前3个文件
for npz_file in npz_files[:3]:
    print(f"\n{'='*70}")
    print(f"文件: {npz_file.name}")
    print('='*70)

    data = np.load(npz_file)
    print(f"Keys: {list(data.keys())}")

    for key in data.keys():
        print(f"  {key}: shape={data[key].shape}, dtype={data[key].dtype}")
