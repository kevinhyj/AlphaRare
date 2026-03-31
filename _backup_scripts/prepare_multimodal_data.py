#!/usr/bin/env python3
"""
准备多模态图数据

节点特征：ESM2 或 ESM2+AF3 combined
边特征：AF3 pair embeddings
"""
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pickle


def load_esm2_embeddings(esm2_dir):
    """
    加载ESM2序列级embeddings

    Returns:
        dict: {name: (seq_len, 1280)}
    """
    esm2_dir = Path(esm2_dir)

    # 从之前的ESM2_Sequence_Models加载
    esm2_file = esm2_dir / 'esm2_sequence_embeddings.npy'
    lengths_file = esm2_dir / 'sequence_lengths.npy'
    info_file = esm2_dir / 'sequence_info.csv'

    if not esm2_file.exists():
        raise FileNotFoundError(f"ESM2 embeddings not found: {esm2_file}")

    embeddings = np.load(esm2_file)  # (36, max_len, 1280)
    lengths = np.load(lengths_file)  # (36,)
    info = pd.read_csv(info_file)

    # 构建字典
    esm2_dict = {}
    for i, row in info.iterrows():
        name = row['name']
        length = row['length']
        # 去掉padding
        esm2_dict[name] = embeddings[i, :length, :]

    print(f"加载了 {len(esm2_dict)} 个ESM2 embeddings")
    return esm2_dict


def load_af3_single_embeddings(npz_dir):
    """
    加载AF3 single embeddings

    Returns:
        dict: {name: (seq_len, 384)}
    """
    npz_dir = Path(npz_dir)
    npz_files = list(npz_dir.glob('*.npz'))

    af3_single_dict = {}
    for npz_file in npz_files:
        name = npz_file.stem.replace('_monomer_seed-1_embeddings', '')
        data = np.load(npz_file)
        af3_single_dict[name] = data['single_embeddings']

    print(f"加载了 {len(af3_single_dict)} 个AF3 single embeddings")
    return af3_single_dict


def load_af3_pair_embeddings(npz_dir):
    """
    加载AF3 pair embeddings

    Returns:
        dict: {name: (seq_len, seq_len, 128)}
    """
    npz_dir = Path(npz_dir)
    npz_files = list(npz_dir.glob('*.npz'))

    af3_pair_dict = {}
    for npz_file in npz_files:
        name = npz_file.stem.replace('_monomer_seed-1_embeddings', '')
        data = np.load(npz_file)
        af3_pair_dict[name] = data['pair_embeddings']

    print(f"加载了 {len(af3_pair_dict)} 个AF3 pair embeddings")
    return af3_pair_dict


def prepare_esm2_graph_data(esm2_dict, af3_pair_dict, activity_df, output_path):
    """
    准备图数据：节点=ESM2，边=AF3 pair
    """
    activity_dict = dict(zip(activity_df['Name'], activity_df['sensing_fold']))

    graph_data_list = []

    print("\n准备 ESM2 + AF3_Pair 图数据...")
    for name in tqdm(esm2_dict.keys()):
        if name not in activity_dict:
            continue

        if name not in af3_pair_dict:
            print(f"警告: {name} 缺少AF3 pair embedding，跳过")
            continue

        esm2_emb = esm2_dict[name]  # (seq_len, 1280)
        pair_emb = af3_pair_dict[name]  # (seq_len, seq_len, 128)

        # 检查长度一致性，取最小长度对齐
        esm2_len = esm2_emb.shape[0]
        af3_len = pair_emb.shape[0]

        if esm2_len != af3_len:
            # 取较短的长度
            min_len = min(esm2_len, af3_len)
            esm2_emb = esm2_emb[:min_len, :]
            pair_emb = pair_emb[:min_len, :min_len, :]
            # print(f"对齐: {name} ESM2={esm2_len}, AF3={af3_len} → 使用{min_len}")

        graph_data = {
            'name': name,
            'node_features': esm2_emb,  # ESM2作为节点
            'edge_features': pair_emb,   # AF3 pair作为边
            'seq_len': esm2_emb.shape[0],
            'label': activity_dict[name]
        }

        graph_data_list.append(graph_data)

    print(f"\n成功创建 {len(graph_data_list)} 个图")

    # 保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'wb') as f:
        pickle.dump(graph_data_list, f)

    print(f"已保存到 {output_path}")

    return graph_data_list


def prepare_combined_graph_data(esm2_dict, af3_single_dict, af3_pair_dict, activity_df, output_path):
    """
    准备图数据：节点=ESM2+AF3_Single，边=AF3 pair
    """
    activity_dict = dict(zip(activity_df['Name'], activity_df['sensing_fold']))

    graph_data_list = []

    print("\n准备 ESM2+AF3_Single + AF3_Pair 图数据...")
    for name in tqdm(esm2_dict.keys()):
        if name not in activity_dict:
            continue

        if name not in af3_single_dict or name not in af3_pair_dict:
            print(f"警告: {name} 缺少AF3 embeddings，跳过")
            continue

        esm2_emb = esm2_dict[name]  # (seq_len, 1280)
        af3_single = af3_single_dict[name]  # (seq_len, 384)
        pair_emb = af3_pair_dict[name]  # (seq_len, seq_len, 128)

        # 检查长度一致性，取最小长度对齐
        esm2_len = esm2_emb.shape[0]
        af3_single_len = af3_single.shape[0]
        af3_pair_len = pair_emb.shape[0]

        min_len = min(esm2_len, af3_single_len, af3_pair_len)

        if not (esm2_len == af3_single_len == af3_pair_len):
            esm2_emb = esm2_emb[:min_len, :]
            af3_single = af3_single[:min_len, :]
            pair_emb = pair_emb[:min_len, :min_len, :]
            # print(f"对齐: {name} ESM2={esm2_len}, AF3_single={af3_single_len}, AF3_pair={af3_pair_len} → 使用{min_len}")

        # 拼接ESM2和AF3 single
        combined_node = np.concatenate([esm2_emb, af3_single], axis=-1)  # (seq_len, 1664)

        graph_data = {
            'name': name,
            'node_features': combined_node,  # ESM2+AF3作为节点
            'edge_features': pair_emb,        # AF3 pair作为边
            'seq_len': combined_node.shape[0],
            'label': activity_dict[name]
        }

        graph_data_list.append(graph_data)

    print(f"\n成功创建 {len(graph_data_list)} 个图")

    # 保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'wb') as f:
        pickle.dump(graph_data_list, f)

    print(f"已保存到 {output_path}")

    return graph_data_list


def main():
    print("=" * 70)
    print("准备多模态图数据")
    print("=" * 70)

    # 路径
    esm2_dir = Path('../ESM2_Sequence_Models/features')
    af3_npz_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    activity_csv = Path('../combined_AF3_ESM2/NTD_activity.csv')

    # 加载活性标签
    print("\n=== 加载活性标签 ===")
    activity_df = pd.read_csv(activity_csv)
    print(f"加载了 {len(activity_df)} 个活性值")

    # 加载ESM2
    print("\n=== 加载ESM2 embeddings ===")
    esm2_dict = load_esm2_embeddings(esm2_dir)

    # 加载AF3
    print("\n=== 加载AF3 embeddings ===")
    af3_single_dict = load_af3_single_embeddings(af3_npz_dir)
    af3_pair_dict = load_af3_pair_embeddings(af3_npz_dir)

    # ========== 方案1: 节点=ESM2, 边=AF3_Pair ==========
    output1 = Path('data/esm2_af3pair_graph_data.pkl')
    graph_data_esm2 = prepare_esm2_graph_data(
        esm2_dict, af3_pair_dict, activity_df, output1
    )

    # 统计
    print("\n" + "=" * 70)
    print("方案1统计: 节点=ESM2 (1280D), 边=AF3_Pair (128D)")
    print("=" * 70)
    seq_lens = [g['seq_len'] for g in graph_data_esm2]
    print(f"样本数: {len(graph_data_esm2)}")
    print(f"序列长度: {min(seq_lens)}-{max(seq_lens)} (平均{np.mean(seq_lens):.1f})")
    print(f"节点特征维度: 1280")
    print(f"边特征维度: 128")

    # ========== 方案2: 节点=ESM2+AF3_Single, 边=AF3_Pair ==========
    output2 = Path('data/combined_af3pair_graph_data.pkl')
    graph_data_combined = prepare_combined_graph_data(
        esm2_dict, af3_single_dict, af3_pair_dict, activity_df, output2
    )

    # 统计
    print("\n" + "=" * 70)
    print("方案2统计: 节点=ESM2+AF3_Single (1664D), 边=AF3_Pair (128D)")
    print("=" * 70)
    seq_lens = [g['seq_len'] for g in graph_data_combined]
    print(f"样本数: {len(graph_data_combined)}")
    print(f"序列长度: {min(seq_lens)}-{max(seq_lens)} (平均{np.mean(seq_lens):.1f})")
    print(f"节点特征维度: 1664 (1280 ESM2 + 384 AF3)")
    print(f"边特征维度: 128")

    # 示例
    print("\n" + "=" * 70)
    print("示例：第一个图")
    print("=" * 70)
    example = graph_data_combined[0]
    print(f"名称: {example['name']}")
    print(f"序列长度: {example['seq_len']}")
    print(f"节点特征: {example['node_features'].shape}")
    print(f"边特征: {example['edge_features'].shape}")
    print(f"标签: {example['label']:.3f}")

    print("\n" + "=" * 70)
    print("数据准备完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
