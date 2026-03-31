#!/usr/bin/env python3
"""
提取序列级别的ESM2特征（保留序列长度维度）
不进行mean pooling，为序列模型准备输入
"""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm


def load_esm2_embeddings(esm2_dir):
    """
    从EvolvePro提取的ESM2输出加载序列级embeddings

    ESM2输出格式：
    - mean_representations.pt: 已经mean pooled的 (不用)
    - representations/*.pt: 每个序列的完整表示 (使用这个)
    """
    esm2_path = Path(esm2_dir)

    # 查找ESM2输出文件
    if (esm2_path / 'representations').exists():
        # EvolvePro格式
        repr_dir = esm2_path / 'representations'
        repr_files = list(repr_dir.glob('*.pt'))
        print(f"找到 {len(repr_files)} 个representation文件")

        embeddings_dict = {}
        for file in tqdm(repr_files, desc="加载ESM2序列特征"):
            # 文件名通常是 <name>.pt
            name = file.stem
            data = torch.load(file, map_location='cpu')

            # ESM2输出格式: (1, seq_len+2, 1280)
            # +2 是因为有 <cls> 和 <eos> tokens
            # 我们去掉这两个特殊token，只保留序列部分
            if isinstance(data, dict) and 'representations' in data:
                # 提取最后一层的表示
                last_layer = max(data['representations'].keys())
                seq_emb = data['representations'][last_layer][0, 1:-1, :]  # 去掉cls和eos
            elif isinstance(data, torch.Tensor):
                if data.ndim == 3:
                    seq_emb = data[0, 1:-1, :]
                else:
                    seq_emb = data[1:-1, :]
            else:
                print(f"警告: 未知格式 {file}")
                continue

            embeddings_dict[name] = seq_emb.numpy()

        return embeddings_dict

    else:
        raise FileNotFoundError(f"找不到ESM2输出目录: {esm2_dir}")


def pad_sequences(embeddings_dict, max_len=None):
    """
    填充序列到相同长度

    Args:
        embeddings_dict: {name: (seq_len, 1280)}
        max_len: 最大长度，如果None则用最长序列的长度

    Returns:
        padded_emb: (N, max_len, 1280)
        seq_lengths: (N,) 每个序列的真实长度
        names: list of names
    """
    names = list(embeddings_dict.keys())

    # 找到最长序列
    if max_len is None:
        max_len = max(emb.shape[0] for emb in embeddings_dict.values())

    print(f"\n序列长度统计:")
    lengths = [emb.shape[0] for emb in embeddings_dict.values()]
    print(f"  最短: {min(lengths)}")
    print(f"  最长: {max(lengths)}")
    print(f"  平均: {np.mean(lengths):.1f}")
    print(f"  使用max_len: {max_len}")

    # 填充
    N = len(names)
    D = 1280  # ESM2维度

    padded_emb = np.zeros((N, max_len, D), dtype=np.float32)
    seq_lengths = np.zeros(N, dtype=np.int32)

    for i, name in enumerate(names):
        emb = embeddings_dict[name]
        seq_len = emb.shape[0]

        # 截断或填充
        actual_len = min(seq_len, max_len)
        padded_emb[i, :actual_len, :] = emb[:actual_len, :]
        seq_lengths[i] = actual_len

    return padded_emb, seq_lengths, names


def main():
    print("=" * 70)
    print("提取序列级ESM2特征")
    print("=" * 70)

    # ESM2输出目录
    esm2_dir = Path('../combined_AF3_ESM2/esm2_output')

    if not esm2_dir.exists():
        print(f"错误: ESM2输出目录不存在: {esm2_dir}")
        print("请先运行ESM2特征提取")
        return

    # 加载序列级embeddings
    print("\n=== 加载ESM2序列特征 ===")
    embeddings_dict = load_esm2_embeddings(esm2_dir)

    print(f"\n成功加载 {len(embeddings_dict)} 个序列")

    # 示例：查看第一个序列
    first_name = list(embeddings_dict.keys())[0]
    first_emb = embeddings_dict[first_name]
    print(f"\n示例序列 '{first_name}':")
    print(f"  Shape: {first_emb.shape}")
    print(f"  序列长度: {first_emb.shape[0]}")
    print(f"  特征维度: {first_emb.shape[1]}")

    # 填充序列
    print("\n=== 填充序列 ===")
    padded_emb, seq_lengths, names = pad_sequences(embeddings_dict)

    print(f"\n填充后的数据:")
    print(f"  Shape: {padded_emb.shape}")
    print(f"  (样本数, 最大长度, 特征维度)")

    # 保存
    output_dir = Path('features')
    output_dir.mkdir(exist_ok=True)

    np.save(output_dir / 'esm2_sequence_embeddings.npy', padded_emb)
    np.save(output_dir / 'sequence_lengths.npy', seq_lengths)

    # 保存名称映射
    with open(output_dir / 'sequence_names.txt', 'w') as f:
        for name in names:
            f.write(f"{name}\n")

    print(f"\n特征已保存到 {output_dir}/")
    print("  - esm2_sequence_embeddings.npy  (序列级embeddings)")
    print("  - sequence_lengths.npy          (每个序列的真实长度)")
    print("  - sequence_names.txt            (序列名称)")

    print("\n" + "=" * 70)
    print("特征提取完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
