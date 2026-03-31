"""
准备 CHD binder 数据集

特征配置: esm2_boltz2_combined
- 节点特征: ESM2 layer 32 (1280D) + Boltz2 single (384D) = 1664D
- 边特征: Boltz2 pair (128D)
- 图结构: Top-K=8 稀疏图
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from tqdm import tqdm


def load_esm2_embedding(npz_file):
    """加载ESM2 per-residue embedding"""
    data = np.load(npz_file)
    return data['representations']  # (seq_len, 1280)


def load_boltz2_embeddings(npz_file, binder_length):
    """从Boltz2文件加载embeddings并提取binder部分"""
    data = np.load(npz_file)
    single_emb = data['s'][0, :binder_length, :]  # (binder_len, 384)
    pair_emb = data['z'][0, :binder_length, :binder_length, :]  # (binder_len, binder_len, 128)
    return single_emb, pair_emb


def construct_topk_graph(pair_embeddings, k=8):
    """构建Top-K=8稀疏图"""
    seq_len = pair_embeddings.shape[0]
    pair_norms = np.linalg.norm(pair_embeddings, axis=-1)

    edge_index_list = []
    edge_feature_list = []

    for i in range(seq_len):
        neighbors = []
        for offset in [-2, -1, 1, 2]:
            j = i + offset
            if 0 <= j < seq_len:
                neighbors.append(j)
                edge_index_list.append([i, j])
                edge_feature_list.append(pair_embeddings[i, j])

        scores = pair_norms[i].copy()
        scores[i] = -np.inf
        for j in neighbors:
            scores[j] = -np.inf

        if k > 0:
            top_k_indices = np.argsort(scores)[-k:]
            for j in top_k_indices:
                if scores[j] > -np.inf:
                    edge_index_list.append([i, j])
                    edge_feature_list.append(pair_embeddings[i, j])

    if len(edge_index_list) == 0:
        edge_index_list = [[0, 0]]
        edge_feature_list = [np.zeros(128)]

    edge_index = np.array(edge_index_list).T
    edge_features = np.array(edge_feature_list)

    return edge_index, edge_features


def prepare_chd_combined_data():
    """准备CHD binder combined数据集"""

    print("="*80)
    print("准备 CHD binder 数据集 (ESM2 + Boltz2 combined)")
    print("="*80)

    # 路径配置
    activity_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/CHD_binder_sensing_folds.csv')
    boltz2_dir = Path('/data3/CHD_boltz2_embeddings')
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/esm2_layer32_per_residue')

    # 读取数据
    df = pd.read_csv(activity_file)
    df['binder_length'] = df['sequence'].str.replace('*', '', regex=False).str.len()

    print(f"\n训练样本数量: {len(df)}")
    print(f"Binder长度范围: [{df['binder_length'].min()}, {df['binder_length'].max()}]")
    print(f"活性范围: [{df['sensing folds'].min():.4f}, {df['sensing folds'].max():.4f}]")

    graph_data_list = []
    failed_samples = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        name = row['name']
        binder_length = row['binder_length']
        activity = row['sensing folds']

        try:
            # 加载ESM2 embedding
            esm2_file = esm2_dir / f"{name}.npz"
            esm2_emb = load_esm2_embedding(esm2_file)  # (seq_len, 1280)

            # 加载Boltz2 embeddings
            boltz2_file = boltz2_dir / f"embeddings_{name}.npz"
            boltz2_single, boltz2_pair = load_boltz2_embeddings(boltz2_file, binder_length)

            # 长度对齐
            esm2_len = esm2_emb.shape[0]
            boltz2_len = boltz2_single.shape[0]

            if esm2_len != boltz2_len:
                min_len = min(esm2_len, boltz2_len)
                esm2_emb = esm2_emb[:min_len, :]
                boltz2_single = boltz2_single[:min_len, :]
                boltz2_pair = boltz2_pair[:min_len, :min_len, :]

            # 合并节点特征: ESM2 (1280D) + Boltz2 (384D) = 1664D
            combined_node_features = np.concatenate([esm2_emb, boltz2_single], axis=1)  # (seq_len, 1664)

            # 构建Top-K=8图
            edge_index, edge_features = construct_topk_graph(boltz2_pair, k=8)

            # 保存图数据
            graph_data = {
                'name': name,
                'node_features': combined_node_features,  # (seq_len, 1664)
                'edge_index': edge_index,  # (2, num_edges)
                'edge_features': edge_features,  # (num_edges, 128)
                'num_nodes': combined_node_features.shape[0],
                'num_edges': edge_index.shape[1],
                'activity': activity,
            }

            graph_data_list.append(graph_data)

        except Exception as e:
            print(f"\n警告: {name} 处理失败 - {e}")
            failed_samples.append(name)
            continue

    print(f"\n✓ 成功处理 {len(graph_data_list)} 个样本")
    if failed_samples:
        print(f"✗ 失败样本 ({len(failed_samples)}): {failed_samples}")

    # 保存数据
    output_dir = Path('data')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / 'chd_esm2_boltz2_combined_topk8.pkl'

    with open(output_file, 'wb') as f:
        pickle.dump(graph_data_list, f)

    file_size_mb = output_file.stat().st_size / 1024 / 1024
    print(f"\n✓ 保存到: {output_file}")
    print(f"  文件大小: {file_size_mb:.1f} MB")

    # 数据统计
    if len(graph_data_list) > 0:
        node_dims = [g['node_features'].shape[1] for g in graph_data_list]
        num_edges = [g['num_edges'] for g in graph_data_list]
        activities = [g['activity'] for g in graph_data_list]

        print(f"\n数据统计:")
        print(f"  样本数量: {len(graph_data_list)}")
        print(f"  节点特征维度: {node_dims[0]} (ESM2 1280 + Boltz2 384)")
        print(f"  边特征维度: 128")
        print(f"  平均边数: {np.mean(num_edges):.0f}")
        print(f"  边数范围: [{min(num_edges)}, {max(num_edges)}]")
        print(f"  活性均值: {np.mean(activities):.4f}")
        print(f"  活性标准差: {np.std(activities):.4f}")

    print("\n" + "="*80)
    print("✓ 数据准备完成!")
    print("="*80)


if __name__ == "__main__":
    prepare_chd_combined_data()
