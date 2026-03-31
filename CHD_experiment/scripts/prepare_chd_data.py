"""
准备 CHD binder 数据集

特征配置: boltz2_single_only
- 节点特征: Boltz2 single (384D)
- 边特征: Boltz2 pair (128D)
- 图结构: Top-K=8 稀疏图
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from tqdm import tqdm


def load_boltz2_embeddings(npz_file, binder_length):
    """从Boltz2文件加载embeddings并提取binder部分"""
    data = np.load(npz_file)

    # Boltz2格式: 's' for single, 'z' for pair
    # shape: (1, total_len, 384) and (1, total_len, total_len, 128)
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
        # 1. 序列邻边 (±1, ±2)
        neighbors = []
        for offset in [-2, -1, 1, 2]:
            j = i + offset
            if 0 <= j < seq_len:
                neighbors.append(j)
                edge_index_list.append([i, j])
                edge_feature_list.append(pair_embeddings[i, j])

        # 2. Top-K远程边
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


def prepare_chd_data():
    """准备CHD binder图数据"""

    print("="*80)
    print("准备 CHD binder 数据集 (Boltz2 single only)")
    print("="*80)

    # 路径配置
    activity_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/CHD_binder_sensing_folds.csv')
    boltz2_dir = Path('/data3/CHD_boltz2_embeddings')

    # 读取数据
    df = pd.read_csv(activity_file)

    # 计算binder长度 (去掉*突变标记)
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
            # 加载Boltz2 embeddings
            boltz2_file = boltz2_dir / f"embeddings_{name}.npz"
            single_emb, pair_emb = load_boltz2_embeddings(boltz2_file, binder_length)

            # 构建Top-K=8图
            edge_index, edge_features = construct_topk_graph(pair_emb, k=8)

            # 保存图数据
            graph_data = {
                'name': name,
                'node_features': single_emb,  # (seq_len, 384)
                'edge_index': edge_index,  # (2, num_edges)
                'edge_features': edge_features,  # (num_edges, 128)
                'num_nodes': single_emb.shape[0],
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
    output_file = output_dir / 'chd_boltz2_single_topk8.pkl'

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
        print(f"  节点特征维度: {node_dims[0]}")
        print(f"  边特征维度: 128")
        print(f"  平均边数: {np.mean(num_edges):.0f}")
        print(f"  边数范围: [{min(num_edges)}, {max(num_edges)}]")
        print(f"  活性均值: {np.mean(activities):.4f}")
        print(f"  活性标准差: {np.std(activities):.4f}")

    print("\n" + "="*80)
    print("✓ 数据准备完成!")
    print("="*80)


if __name__ == "__main__":
    prepare_chd_data()
