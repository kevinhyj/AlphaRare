"""
提取10874个候选序列的ESM2 embeddings

基于 AF3_GNN/extract_esm2_layers.py 修改
提取 layer 32 用于GNN模型预测

作者：Claude Code
日期：2025-11-13
"""

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys
import pandas as pd

# 添加ESM路径
sys.path.insert(0, '/data4/huangyanjie/rna_benchmark/esm')

from esm import pretrained


def extract_multilayer_embeddings(model, sequence, layers_to_extract, device='cuda'):
    """
    提取指定层的embeddings

    Args:
        model: ESM2模型
        sequence: 蛋白质序列
        layers_to_extract: 要提取的层索引列表 [25, 26, ..., 32]
        device: 设备 ('cuda' or 'cpu')

    Returns:
        layer_embeddings: {layer_idx: (seq_len, 1280)}
    """
    # 准备输入
    batch_converter = model.alphabet.get_batch_converter()
    data = [("protein", sequence)]
    batch_labels, batch_strs, batch_tokens = batch_converter(data)

    # 移动到GPU
    if device == 'cuda' and torch.cuda.is_available():
        batch_tokens = batch_tokens.cuda()

    # 前向传播，提取所有层
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=layers_to_extract, return_contacts=False)

    # 提取每层的表示（去掉BOS/EOS token）
    layer_embeddings = {}
    for layer_idx in layers_to_extract:
        # results["representations"][layer_idx]: (batch=1, seq_len+2, 1280)
        # 去掉第一个和最后一个token（BOS和EOS）
        emb = results["representations"][layer_idx][0, 1:-1, :].cpu().numpy()
        layer_embeddings[layer_idx] = emb

    return layer_embeddings


def main():
    """
    提取10874个候选序列的多层ESM2 embeddings
    """
    # 配置
    sequences_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')
    output_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_embeddings')
    output_dir.mkdir(parents=True, exist_ok=True)

    # ESM2-33层模型，提取最后8层 (layer 25-32)
    layers_to_extract = list(range(25, 33))  # [25, 26, 27, 28, 29, 30, 31, 32]
    print(f"将提取层: {layers_to_extract}")

    # 加载模型
    print("加载 ESM2 模型 (esm2_t33_650M_UR50D)...")
    model, alphabet = pretrained.esm2_t33_650M_UR50D()
    model.eval()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        model = model.cuda()
        print("使用 GPU")
    else:
        print("使用 CPU")

    # 读取序列
    df = pd.read_csv(sequences_file)
    print(f"\n读取到 {len(df)} 个序列")
    print(f"CSV列名: {df.columns.tolist()}")

    # 检查序列长度分布
    seq_lengths = df['mutated_sequence'].str.len()
    print(f"\n序列长度统计:")
    print(f"  最小长度: {seq_lengths.min()}")
    print(f"  最大长度: {seq_lengths.max()}")
    print(f"  平均长度: {seq_lengths.mean():.1f}")

    # 处理每个序列
    success_count = 0
    error_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="提取ESM2 embeddings"):
        mutation_id = row['mutation_id']
        sequence = row['mutated_sequence']

        try:
            # 提取多层embeddings
            layer_embeddings = extract_multilayer_embeddings(model, sequence, layers_to_extract, device=device)

            # 保存为单个NPZ文件，包含所有层
            output_file = output_dir / f"{mutation_id}.npz"
            np.savez(
                output_file,
                **{f'layer_{layer}': emb for layer, emb in layer_embeddings.items()}
            )

            success_count += 1

            # 验证第一个样本
            if idx == 0:
                print(f"\n示例: {mutation_id}")
                print(f"  序列长度: {len(sequence)}")
                for layer in layers_to_extract:
                    print(f"  Layer {layer}: {layer_embeddings[layer].shape}")

        except Exception as e:
            print(f"\n错误: {mutation_id}: {e}")
            error_count += 1
            continue

    print(f"\n" + "="*70)
    print(f"提取完成!")
    print(f"  成功: {success_count}/{len(df)}")
    print(f"  失败: {error_count}/{len(df)}")
    print(f"  输出目录: {output_dir}")
    print(f"  每个文件包含 {len(layers_to_extract)} 层的embeddings")
    print("="*70)


if __name__ == '__main__':
    main()
