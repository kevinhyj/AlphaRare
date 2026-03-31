"""
准备混合边特征数据集

边特征: monomer pair (128D) + with_receptor pair (128D) = 256D
节点特征:
1. af3_single_only (384D)
2. esm2_af3_combined (1664D)

图结构: Top-K=8 稀疏图
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from tqdm import tqdm


def load_esm2_embedding(pt_file, layer=32):
    """从.pt文件加载ESM2 layer 32 embedding"""
    import torch
    data = torch.load(pt_file, map_location='cpu', weights_only=False)
    return data['representations'][layer].numpy()


def load_af3_embeddings(npz_file, binder_length):
    """从npz文件加载AF3 embeddings并提取binder部分"""
    data = np.load(npz_file)
    single_emb = data['single_embeddings'][:binder_length, :]
    pair_emb = data['pair_embeddings'][:binder_length, :binder_length, :]
    return single_emb, pair_emb


def construct_topk_graph_hybrid(monomer_pair, with_receptor_pair, k=8):
    """
    构建Top-K=8稀疏图，边特征为monomer + with_receptor拼接

    Args:
        monomer_pair: (seq_len, seq_len, 128)
        with_receptor_pair: (seq_len, seq_len, 128)
        k: Top-K边数量

    Returns:
        edge_index: (2, num_edges)
        edge_features: (num_edges, 256) - 拼接后的边特征
    """
    seq_len = monomer_pair.shape[0]

    # 使用with_receptor pair的L2 norm作为重要性评分
    pair_norms = np.linalg.norm(with_receptor_pair, axis=-1)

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
                # 拼接monomer和with_receptor的边特征
                edge_feat = np.concatenate([monomer_pair[i, j], with_receptor_pair[i, j]])
                edge_feature_list.append(edge_feat)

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
                    edge_feat = np.concatenate([monomer_pair[i, j], with_receptor_pair[i, j]])
                    edge_feature_list.append(edge_feat)

    if len(edge_index_list) == 0:
        edge_index_list = [[0, 0]]
        edge_feature_list = [np.zeros(256)]

    edge_index = np.array(edge_index_list).T
    edge_features = np.array(edge_feature_list)

    return edge_index, edge_features


def prepare_all_variants():
    """准备2种节点特征变体的混合pair图数据"""

    print("="*80)
    print("准备混合边特征数据集")
    print("边特征: monomer pair (128D) + with_receptor pair (128D) = 256D")
    print("="*80)

    # 路径配置
    activity_file = Path('../NTD_activity.csv')
    seq_file = Path('../NTD_sequences.csv')
    esm2_dir = Path('../Candidates_Prediction/candidates_esm2_pt')
    monomer_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    with_receptor_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/with_receptor')

    # 读取数据
    activity_df = pd.read_csv(activity_file)
    seq_df = pd.read_csv(seq_file)

    # 合并数据
    df = activity_df.merge(seq_df, on='Name')
    df['binder_length'] = df['sequence'].str.len()

    print(f"\n训练样本数量: {len(df)}")
    print(f"Binder长度范围: [{df['binder_length'].min()}, {df['binder_length'].max()}]")

    # 准备2种变体
    variants = {
        'af3_single_only': {
            'node_dim': 384,
            'description': 'AF3 single only + hybrid pair'
        },
        'esm2_af3_combined': {
            'node_dim': 1664,
            'description': 'ESM2 + AF3 single + hybrid pair'
        }
    }

    for variant_name, variant_info in variants.items():
        print(f"\n{'='*80}")
        print(f"准备变体: {variant_name}")
        print(f"描述: {variant_info['description']}")
        print(f"节点维度: {variant_info['node_dim']}")
        print(f"边维度: 256 (monomer 128 + with_receptor 128)")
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
                parts = name.rsplit('_', 1)
                if len(parts) == 2:
                    esm2_filename = parts[0] + '_' + parts[1].upper() + '.pt'
                else:
                    esm2_filename = name.upper() + '.pt'
                esm2_file = esm2_dir / esm2_filename
                esm2_emb = load_esm2_embedding(esm2_file, layer=32)

                # 加载monomer AF3 embeddings
                monomer_file = monomer_dir / f"{name}_monomer_seed-1_embeddings.npz"
                monomer_single, monomer_pair = load_af3_embeddings(monomer_file, binder_length)

                # 加载with_receptor AF3 embeddings
                with_receptor_file = with_receptor_dir / f"{name}_seed-1_embeddings.npz"
                wr_single, wr_pair = load_af3_embeddings(with_receptor_file, binder_length)

                # 长度对齐检查
                esm2_len = esm2_emb.shape[0]
                monomer_len = monomer_single.shape[0]
                wr_len = wr_single.shape[0]

                min_len = min(esm2_len, monomer_len, wr_len)
                esm2_emb = esm2_emb[:min_len, :]
                monomer_single = monomer_single[:min_len, :]
                monomer_pair = monomer_pair[:min_len, :min_len, :]
                wr_single = wr_single[:min_len, :]
                wr_pair = wr_pair[:min_len, :min_len, :]

                # 根据变体选择节点特征（使用with_receptor的single）
                if variant_name == 'af3_single_only':
                    node_features = wr_single  # (seq_len, 384)
                elif variant_name == 'esm2_af3_combined':
                    node_features = np.concatenate([esm2_emb, wr_single], axis=1)  # (seq_len, 1664)

                # 构建混合边特征图 (monomer pair + with_receptor pair)
                edge_index, edge_features = construct_topk_graph_hybrid(monomer_pair, wr_pair, k=8)

                # 保存图数据
                graph_data = {
                    'name': name,
                    'node_features': node_features,  # (seq_len, node_dim)
                    'edge_index': edge_index,  # (2, num_edges)
                    'edge_features': edge_features,  # (num_edges, 256)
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
        output_file = Path(f'data/hybrid_pair_{variant_name}_topk8.pkl')
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'wb') as f:
            pickle.dump(graph_data_list, f)

        file_size_mb = output_file.stat().st_size / 1024 / 1024
        print(f"\n✓ 保存到: {output_file}")
        print(f"  文件大小: {file_size_mb:.1f} MB")

        # 数据统计
        if len(graph_data_list) > 0:
            node_dims = [g['node_features'].shape[1] for g in graph_data_list]
            edge_dims = [g['edge_features'].shape[1] for g in graph_data_list]
            num_edges = [g['num_edges'] for g in graph_data_list]

            print(f"\n数据统计:")
            print(f"  样本数量: {len(graph_data_list)}")
            print(f"  节点特征维度: {node_dims[0]}")
            print(f"  边特征维度: {edge_dims[0]}")
            print(f"  平均边数: {np.mean(num_edges):.0f}")
            print(f"  边数范围: [{min(num_edges)}, {max(num_edges)}]")
        else:
            print(f"\n⚠️  警告: 该变体没有成功处理任何样本!")

    print("\n" + "="*80)
    print("✓ 所有变体数据准备完成!")
    print("="*80)

    print("\n生成的文件:")
    for variant_name in variants.keys():
        output_file = Path(f'data/hybrid_pair_{variant_name}_topk8.pkl')
        if output_file.exists():
            size_mb = output_file.stat().st_size / 1024 / 1024
            print(f"  {output_file.name:<45} ({size_mb:6.1f} MB)")


if __name__ == "__main__":
    prepare_all_variants()
