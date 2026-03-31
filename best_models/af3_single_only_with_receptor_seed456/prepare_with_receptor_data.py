"""
准备 with_receptor 数据集

提取3种节点特征组合:
1. ESM2 only (1280D)
2. AF3 single only (384D)
3. ESM2 + AF3 single (1664D)

边特征: AF3 pair embeddings from with_receptor (128D)
图结构: Top-K=8 稀疏图
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from tqdm import tqdm
import sys


def load_esm2_embedding(pt_file, layer=32):
    """从.pt文件加载ESM2 layer 32 embedding"""
    import torch
    data = torch.load(pt_file, map_location='cpu')
    return data['representations'][layer].numpy()


def load_af3_embeddings(npz_file, binder_length):
    """从with_receptor文件加载AF3 embeddings并提取binder部分"""
    data = np.load(npz_file)

    # 提取binder部分
    single_emb = data['single_embeddings'][:binder_length, :]  # (binder_len, 384)
    pair_emb = data['pair_embeddings'][:binder_length, :binder_length, :]  # (binder_len, binder_len, 128)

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


def prepare_all_variants():
    """准备3种节点特征变体的图数据"""

    print("="*80)
    print("准备 with_receptor 数据集 (3种节点特征)")
    print("="*80)

    # 路径配置
    activity_file = Path('../NTD_activity.csv')
    seq_file = Path('../NTD_sequences.csv')
    esm2_dir = Path('../Candidates_Prediction/candidates_esm2_pt')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/with_receptor')

    # 读取数据
    activity_df = pd.read_csv(activity_file)
    seq_df = pd.read_csv(seq_file)

    # 合并数据
    df = activity_df.merge(seq_df, on='Name')
    df['binder_length'] = df['sequence'].str.len()

    print(f"\n训练样本数量: {len(df)}")
    print(f"Binder长度范围: [{df['binder_length'].min()}, {df['binder_length'].max()}]")

    # 准备3种变体
    variants = {
        'esm2_only': {
            'node_dim': 1280,
            'description': 'ESM2 embeddings only'
        },
        'af3_single_only': {
            'node_dim': 384,
            'description': 'AF3 single embeddings only'
        },
        'esm2_af3_combined': {
            'node_dim': 1664,
            'description': 'ESM2 + AF3 single concatenated'
        }
    }

    for variant_name, variant_info in variants.items():
        print(f"\n{'='*80}")
        print(f"准备变体: {variant_name}")
        print(f"描述: {variant_info['description']}")
        print(f"节点维度: {variant_info['node_dim']}")
        print(f"{'='*80}")

        graph_data_list = []
        failed_samples = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {variant_name}"):
            name = row['Name']
            binder_length = row['binder_length']
            activity = row['sensing_fold']
            ntd_fl = row['+NTD_FL']

            try:
                # 加载ESM2 embedding
                # 文件名格式: 保留原名，但最后的氨基酸部分大写
                parts = name.rsplit('_', 1)
                if len(parts) == 2:
                    esm2_filename = parts[0] + '_' + parts[1].upper() + '.pt'
                else:
                    esm2_filename = name.upper() + '.pt'
                esm2_file = esm2_dir / esm2_filename
                esm2_emb = load_esm2_embedding(esm2_file, layer=32)  # (binder_len, 1280)

                # 加载AF3 embeddings from with_receptor
                af3_file = af3_dir / f"{name}_seed-1_embeddings.npz"
                af3_single, af3_pair = load_af3_embeddings(af3_file, binder_length)  # (binder_len, 384), (binder_len, binder_len, 128)

                # 长度对齐检查
                esm2_len = esm2_emb.shape[0]
                af3_len = af3_single.shape[0]

                if esm2_len != af3_len:
                    min_len = min(esm2_len, af3_len)
                    esm2_emb = esm2_emb[:min_len, :]
                    af3_single = af3_single[:min_len, :]
                    af3_pair = af3_pair[:min_len, :min_len, :]

                # 根据变体选择节点特征
                if variant_name == 'esm2_only':
                    node_features = esm2_emb  # (seq_len, 1280)
                elif variant_name == 'af3_single_only':
                    node_features = af3_single  # (seq_len, 384)
                elif variant_name == 'esm2_af3_combined':
                    node_features = np.concatenate([esm2_emb, af3_single], axis=1)  # (seq_len, 1664)

                # 构建Top-K=8图 (边特征都是AF3 pair)
                edge_index, edge_features = construct_topk_graph(af3_pair, k=8)

                # 保存图数据
                graph_data = {
                    'name': name,
                    'node_features': node_features,  # (seq_len, node_dim)
                    'edge_index': edge_index,  # (2, num_edges)
                    'edge_features': edge_features,  # (num_edges, 128)
                    'num_nodes': node_features.shape[0],
                    'num_edges': edge_index.shape[1],
                    'activity': activity,
                    'ntd_fl': ntd_fl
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
        output_file = Path(f'data/with_receptor_{variant_name}_topk8.pkl')
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'wb') as f:
            pickle.dump(graph_data_list, f)

        file_size_mb = output_file.stat().st_size / 1024 / 1024
        print(f"\n✓ 保存到: {output_file}")
        print(f"  文件大小: {file_size_mb:.1f} MB")

        # 数据统计
        if len(graph_data_list) > 0:
            node_dims = [g['node_features'].shape[1] for g in graph_data_list]
            num_edges = [g['num_edges'] for g in graph_data_list]

            print(f"\n数据统计:")
            print(f"  样本数量: {len(graph_data_list)}")
            print(f"  节点特征维度: {node_dims[0]}")
            print(f"  边特征维度: 128")
            print(f"  平均边数: {np.mean(num_edges):.0f}")
            print(f"  边数范围: [{min(num_edges)}, {max(num_edges)}]")
        else:
            print(f"\n⚠️  警告: 该变体没有成功处理任何样本!")

    print("\n" + "="*80)
    print("✓ 所有变体数据准备完成!")
    print("="*80)

    print("\n生成的文件:")
    for variant_name in variants.keys():
        output_file = Path(f'data/with_receptor_{variant_name}_topk8.pkl')
        if output_file.exists():
            size_mb = output_file.stat().st_size / 1024 / 1024
            print(f"  {output_file.name:<45} ({size_mb:6.1f} MB)")


if __name__ == "__main__":
    prepare_all_variants()
