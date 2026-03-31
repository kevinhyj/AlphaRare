"""
提取CHD序列的ESM2 layer 32 per-residue embeddings

用法:
    conda activate plm
    python extract_chd_esm2.py
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import sys

# 添加路径
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro')

try:
    import esm
except ImportError:
    print("请安装 fair-esm: pip install fair-esm")


def extract_esm2_layer32(model, alphabet, sequence, device='cuda'):
    """
    提取ESM2 layer 32的per-residue embeddings

    Args:
        model: ESM2模型
        alphabet: ESM2 alphabet
        sequence: 蛋白质序列
        device: 设备

    Returns:
        emb: (seq_len, 1280) per-residue embeddings
    """
    # 准备输入 - fair-esm 2.0 API
    batch_converter = alphabet.get_batch_converter()
    data = [("protein", sequence)]
    batch_labels, batch_strs, batch_tokens = batch_converter(data)

    # 移动到GPU
    if device == 'cuda' and torch.cuda.is_available():
        batch_tokens = batch_tokens.cuda()

    # 前向传播，提取layer 32
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[32], return_contacts=False)

    # 提取layer 32的表示（去掉BOS/EOS token）
    # results["representations"][32]: (batch=1, seq_len+2, 1280)
    emb = results["representations"][32][0, 1:-1, :].cpu().numpy()

    return emb


def main():
    # 配置
    activity_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/CHD_binder_sensing_folds.csv')
    output_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/esm2_layer32_per_residue')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("提取CHD ESM2 Layer 32 Per-Residue Embeddings")
    print("="*80)

    # 加载模型 - 使用fair-esm 2.0 API
    print("\n加载 ESM2 模型 (esm2_t33_650M_UR50D)...")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        model = model.cuda()
        print(f"使用 GPU: {device}")
    else:
        print(f"使用 CPU")

    # 读取序列
    df = pd.read_csv(activity_file)
    df['sequence_clean'] = df['sequence'].str.replace('*', '', regex=False)

    print(f"\n读取到 {len(df)} 个序列")
    print(f"Binder长度范围: [{df['sequence_clean'].str.len().min()}, {df['sequence_clean'].str.len().max()}]")

    # 处理每个序列
    success_count = 0
    failed_samples = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="提取ESM2 embeddings"):
        sample_name = row['name']
        sequence = row['sequence_clean']

        try:
            # 提取embeddings
            emb = extract_esm2_layer32(model, alphabet, sequence, device=device)

            # 保存为NPZ文件
            output_file = output_dir / f"{sample_name}.npz"
            np.savez(output_file, representations=emb)

            success_count += 1

        except Exception as e:
            print(f"\n错误: {sample_name}: {e}")
            failed_samples.append(sample_name)
            continue

    print(f"\n" + "="*80)
    print(f"完成! 成功提取 {success_count}/{len(df)} 个序列")
    if failed_samples:
        print(f"失败样本 ({len(failed_samples)}): {failed_samples[:10]}...")
    print(f"保存目录: {output_dir}")
    print("="*80)


if __name__ == '__main__':
    main()
