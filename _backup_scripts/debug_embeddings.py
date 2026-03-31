"""
诊断ESM2和AF3 embedding维度不匹配问题
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path

# 读取序列信息
sequences_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')
df = pd.read_csv(sequences_csv)

# 检查前5个序列
print("检查前5个序列的embedding维度:\n")

esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')
af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')

for idx in range(min(5, len(df))):
    row = df.iloc[idx]
    mutation_id = row['mutation_id']
    mutated_sequence = row['mutated_sequence']

    print(f"\n{idx+1}. {mutation_id}")
    print(f"   CSV序列长度: {len(mutated_sequence)}")

    # 检查ESM2 embedding
    mutation_id_upper = '_'.join([
        mutation_id.split('_')[0],
        mutation_id.split('_')[1],
        mutation_id.split('_')[2],
        mutation_id.split('_')[-1].upper()
    ])

    esm2_file = esm2_dir / f"{mutation_id_upper}.pt"
    if not esm2_file.exists():
        esm2_file = esm2_dir / f"{mutation_id}.pt"

    if esm2_file.exists():
        data = torch.load(esm2_file, map_location='cpu')
        esm2_shape = data['representations'][32].shape
        print(f"   ESM2 embedding shape: {esm2_shape}")
    else:
        print(f"   ESM2文件不存在: {esm2_file.name}")

    # 检查AF3 embedding
    mutation_id_lower = mutation_id.lower()
    af3_file = af3_dir / f"{mutation_id_lower}_monomer_seed-1_embeddings.npz"

    if af3_file.exists():
        af3_data = np.load(af3_file)
        pair_shape = af3_data['pair_embeddings'].shape
        print(f"   AF3 pair shape: {pair_shape}")

        # 检查是否有single embedding
        if 'single_embeddings' in af3_data:
            single_shape = af3_data['single_embeddings'].shape
            print(f"   AF3 single shape: {single_shape}")
    else:
        print(f"   AF3文件不存在: {af3_file.name}")

# 总结
print("\n" + "="*70)
print("问题分析:")
print("如果ESM2和AF3的序列长度不一致，可能原因:")
print("1. AF3预测时使用了binder+NTD复合物(长序列)")
print("2. 候选序列只包含binder部分(短序列)")
print("3. 需要从AF3的pair embedding中提取对应binder部分的子矩阵")
print("="*70)
