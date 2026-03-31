#!/usr/bin/env python3
"""检查npz文件是否包含序列信息"""
import numpy as np
from pathlib import Path

npz_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
npz_files = sorted(list(npz_dir.glob('*.npz')))[:3]

print(f"检查前3个npz文件...")
for npz_file in npz_files:
    print(f"\n{'='*70}")
    print(f"文件: {npz_file.name}")
    print('='*70)

    data = np.load(npz_file, allow_pickle=True)
    print(f"Keys: {list(data.keys())}")

    for key in data.keys():
        value = data[key]
        if hasattr(value, 'shape'):
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        else:
            print(f"  {key}: type={type(value)}, value preview: {str(value)[:200]}")
