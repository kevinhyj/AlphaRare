"""
提取ESM2多层embeddings

提取top 4~8 层（最后8层）用于scalar mix
ESM2-33层模型：提取 layer 25-32

作者：Claude Code
日期：2025-11-11
"""

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys

# 添加EvolvePro路径
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro')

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
    提取所有样本的多层ESM2 embeddings
    """
    # 配置
    sequences_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/NTD_sequences.csv')
    output_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/ESM2_only/esm2_multilayer_embeddings')
    output_dir.mkdir(parents=True, exist_ok=True)

    # ESM2-33层模型，提取最后8层 (layer 25-32)
    layers_to_extract = list(range(25, 33))  # [25, 26, 27, 28, 29, 30, 31, 32]
    print(f"将提取层: {layers_to_extract}")

    # 加载模型
    print("加载 ESM2 模型...")
    model, alphabet = pretrained.esm2_t33_650M_UR50D()
    model.eval()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        model = model.cuda()
        print("使用 GPU")
    else:
        print("使用 CPU")

    # 读取序列
    import pandas as pd
    df = pd.read_csv(sequences_file)
    print(f"\n读取到 {len(df)} 个序列")

    # 处理每个序列
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="提取多层embeddings"):
        sample_name = row['Name']
        sequence = row['sequence']

        try:
            # 提取多层embeddings
            layer_embeddings = extract_multilayer_embeddings(model, sequence, layers_to_extract, device=device)

            # 保存为单个NPZ文件，包含所有层
            output_file = output_dir / f"{sample_name}.npz"
            np.savez(
                output_file,
                **{f'layer_{layer}': emb for layer, emb in layer_embeddings.items()}
            )

            # 验证
            if idx == 0:
                print(f"\n示例: {sample_name}")
                for layer in layers_to_extract:
                    print(f"  Layer {layer}: {layer_embeddings[layer].shape}")

        except Exception as e:
            print(f"\n错误: {sample_name}: {e}")
            continue

    print(f"\n完成! 所有embeddings保存至: {output_dir}")
    print(f"每个文件包含 {len(layers_to_extract)} 层的embeddings")


if __name__ == '__main__':
    main()
