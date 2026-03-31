#!/usr/bin/env python3
"""
从头提取ESM2的序列级特征（不做mean pooling）
"""
import torch
import esm
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def load_sequences(fasta_file):
    """从fasta文件加载序列"""
    sequences = []
    names = []

    with open(fasta_file, 'r') as f:
        current_name = None
        current_seq = []

        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_name is not None:
                    sequences.append(''.join(current_seq))
                    names.append(current_name)
                current_name = line[1:]  # 去掉'>'
                current_seq = []
            else:
                current_seq.append(line)

        # 最后一个序列
        if current_name is not None:
            sequences.append(''.join(current_seq))
            names.append(current_name)

    return names, sequences


def extract_esm2_features(names, sequences, model_name='esm2_t33_650M_UR50D'):
    """
    使用ESM2提取序列级特征

    Args:
        names: 序列名称列表
        sequences: 序列列表
        model_name: ESM2模型名称

    Returns:
        embeddings_dict: {name: (seq_len, 1280)}
    """
    print(f"加载ESM2模型: {model_name}")

    # 加载模型
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model.eval()

    # 检查CUDA
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    model = model.to(device)

    batch_converter = alphabet.get_batch_converter()

    embeddings_dict = {}

    print(f"\n开始提取 {len(names)} 个序列的特征...")

    for name, sequence in tqdm(zip(names, sequences), total=len(names)):
        # 准备输入
        data = [(name, sequence)]
        batch_labels, batch_strs, batch_tokens = batch_converter(data)
        batch_tokens = batch_tokens.to(device)

        # 提取特征
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[33], return_contacts=False)

        # 获取最后一层的表示
        # Shape: (batch_size, seq_len+2, 1280)
        # +2 是因为有 <cls> 和 <eos> tokens
        token_representations = results["representations"][33]

        # 去掉batch维度和特殊tokens
        # token_representations[0, 1:-1] 保留实际序列部分
        seq_emb = token_representations[0, 1:-1].cpu().numpy()

        embeddings_dict[name] = seq_emb

    return embeddings_dict


def pad_sequences(embeddings_dict, max_len=None):
    """填充序列到相同长度"""
    names = list(embeddings_dict.keys())

    # 找到最长序列
    if max_len is None:
        max_len = max(emb.shape[0] for emb in embeddings_dict.values())

    print(f"\n序列长度统计:")
    lengths = [emb.shape[0] for emb in embeddings_dict.values()]
    print(f"  最短: {min(lengths)}")
    print(f"  最长: {max(lengths)}")
    print(f"  平均: {np.mean(lengths):.1f}")
    print(f"  Padding到: {max_len}")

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
    print("从头提取ESM2序列级特征")
    print("=" * 70)

    # Fasta文件路径
    fasta_file = Path('../combined_AF3_ESM2/NTD_36_sequences.fasta')

    if not fasta_file.exists():
        print(f"错误: Fasta文件不存在: {fasta_file}")
        return

    # 加载序列
    print("\n=== 加载序列 ===")
    names, sequences = load_sequences(fasta_file)
    print(f"加载了 {len(names)} 个序列")
    print(f"示例: {names[0]}")
    print(f"序列长度: {len(sequences[0])} aa")

    # 提取ESM2特征
    print("\n=== 提取ESM2特征 ===")
    embeddings_dict = extract_esm2_features(names, sequences)

    # 填充序列
    print("\n=== 填充序列 ===")
    padded_emb, seq_lengths, names = pad_sequences(embeddings_dict)

    print(f"\n填充后的数据:")
    print(f"  Shape: {padded_emb.shape}")
    print(f"  (样本数={padded_emb.shape[0]}, 最大长度={padded_emb.shape[1]}, 特征维度={padded_emb.shape[2]})")

    # 保存
    output_dir = Path('features')
    output_dir.mkdir(exist_ok=True)

    np.save(output_dir / 'esm2_sequence_embeddings.npy', padded_emb)
    np.save(output_dir / 'sequence_lengths.npy', seq_lengths)

    # 保存名称映射
    pd.DataFrame({'name': names, 'length': seq_lengths}).to_csv(
        output_dir / 'sequence_info.csv', index=False
    )

    print(f"\n特征已保存到 {output_dir}/")
    print("  - esm2_sequence_embeddings.npy (36, max_len, 1280)")
    print("  - sequence_lengths.npy         (36,)")
    print("  - sequence_info.csv            (名称和长度)")

    print("\n" + "=" * 70)
    print("特征提取完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
