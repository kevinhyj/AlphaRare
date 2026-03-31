"""
准备Top-K边的图数据

策略：每个残基保留
1. 序列邻边：±1, ±2 位置
2. Top-K 远程边：基于pair_embedding强度选择

作者：Claude Code
日期：2025-11-11
"""

import numpy as np
import pickle
import os
from pathlib import Path
from tqdm import tqdm

def select_topk_edges(pair_emb, k=12, neighbor_range=2):
    """
    为每个节点选择Top-K边

    Args:
        pair_emb: (seq_len, seq_len, 128) pair embeddings
        k: 保留的远程边数量
        neighbor_range: 序列邻居范围（±neighbor_range）

    Returns:
        edge_index: (2, num_edges) 边索引
        edge_features: (num_edges, 128) 边特征
    """
    seq_len = pair_emb.shape[0]

    # 计算边的重要性得分（使用L2 norm）
    edge_scores = np.linalg.norm(pair_emb, axis=-1)  # (seq_len, seq_len)

    edge_list = []
    edge_feat_list = []

    for i in range(seq_len):
        selected_neighbors = set()

        # 1. 添加序列邻边（±1, ±2）
        for offset in range(-neighbor_range, neighbor_range + 1):
            if offset == 0:
                continue
            j = i + offset
            if 0 <= j < seq_len:
                selected_neighbors.add(j)
                edge_list.append([i, j])
                edge_feat_list.append(pair_emb[i, j])

        # 2. 选择Top-K远程边
        # 排除自身和已选的序列邻边
        scores_i = edge_scores[i].copy()
        scores_i[i] = -np.inf  # 排除自身
        for neighbor in selected_neighbors:
            scores_i[neighbor] = -np.inf  # 排除已选邻边

        # 选择Top-K
        topk_indices = np.argsort(scores_i)[-k:][::-1]  # 降序

        for j in topk_indices:
            if scores_i[j] > -np.inf:  # 有效边
                edge_list.append([i, j])
                edge_feat_list.append(pair_emb[i, j])

    if len(edge_list) == 0:
        # 空图情况
        return np.array([[], []], dtype=np.int64), np.array([])

    edge_index = np.array(edge_list).T  # (2, num_edges)
    edge_features = np.array(edge_feat_list)  # (num_edges, 128)

    return edge_index, edge_features


def load_af3_topk_graph(npz_path, esm2_dir, sample_name, top_k=12):
    """
    加载单个样本的Top-K图数据

    Args:
        npz_path: AF3 NPZ文件路径
        esm2_dir: ESM2特征目录
        sample_name: 样本名称
        top_k: 保留的远程边数量

    Returns:
        graph_data: {
            'node_features': (seq_len, 1280) - ESM2
            'edge_index': (2, num_edges)
            'edge_features': (num_edges, 128) - AF3 pair
            'sample_name': str
            'num_edges': int
            'sparsity': float - 稀疏度
        }
    """
    # 1. 加载AF3 pair embeddings
    data = np.load(npz_path)
    pair_emb = data['pair_embeddings']  # (seq_len, seq_len, 128)

    # 2. 加载ESM2节点特征（多层）
    esm2_path = Path(esm2_dir) / f"{sample_name}.npz"
    if not esm2_path.exists():
        return None

    esm2_data = np.load(esm2_path)
    # 使用最后一层（layer 32）作为节点特征
    esm2_emb = esm2_data['layer_32']  # (esm2_len, 1280)

    # 3. 长度对齐
    esm2_len = esm2_emb.shape[0]
    af3_len = pair_emb.shape[0]

    if esm2_len != af3_len:
        min_len = min(esm2_len, af3_len)
        esm2_emb = esm2_emb[:min_len, :]
        pair_emb = pair_emb[:min_len, :min_len, :]

    seq_len = esm2_emb.shape[0]

    # 4. 选择Top-K边
    edge_index, edge_features = select_topk_edges(pair_emb, k=top_k, neighbor_range=2)

    num_edges = edge_index.shape[1]
    max_edges = seq_len * seq_len
    sparsity = 1.0 - (num_edges / max_edges)

    graph_data = {
        'node_features': esm2_emb,
        'edge_index': edge_index,
        'edge_features': edge_features,
        'sample_name': sample_name,
        'num_edges': num_edges,
        'sparsity': sparsity,
        'seq_len': seq_len,
        'top_k': top_k
    }

    return graph_data


def main():
    """
    为不同的Top-K值准备图数据
    """
    # 路径配置
    af3_npz_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/ESM2_only/esm2_multilayer_embeddings')
    activity_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/NTD_activity.csv')
    output_dir = Path('results/topk_graphs')
    output_dir.mkdir(parents=True, exist_ok=True)

    # 只处理训练集的36个样本
    import pandas as pd
    df_activity = pd.read_csv(activity_file)
    train_names = df_activity['Name'].tolist()
    print(f"训练集样本数: {len(train_names)}")

    # 获取对应的NPZ文件
    npz_files = []
    for name in train_names:
        npz_path = af3_npz_dir / f"{name}_monomer_seed-1_embeddings.npz"
        if npz_path.exists():
            npz_files.append(npz_path)
        else:
            print(f"警告: 未找到 {name}_monomer_seed-1_embeddings.npz")

    print(f"找到 {len(npz_files)} 个训练样本的NPZ文件")

    # 对不同的K值进行实验
    k_values = [8, 12, 16, 24]

    for top_k in k_values:
        print(f"\n{'='*60}")
        print(f"处理 Top-K = {top_k}")
        print(f"{'='*60}")

        graphs = []
        total_edges = 0
        total_sparsity = 0

        for npz_path in tqdm(npz_files, desc=f"K={top_k}"):
            # 从文件名中提取样本名 (去掉 _monomer_seed-1_embeddings 后缀)
            sample_name = npz_path.stem.replace('_monomer_seed-1_embeddings', '')

            try:
                graph_data = load_af3_topk_graph(npz_path, esm2_dir, sample_name, top_k=top_k)

                if graph_data is not None:
                    graphs.append(graph_data)
                    total_edges += graph_data['num_edges']
                    total_sparsity += graph_data['sparsity']
            except Exception as e:
                print(f"错误: {sample_name}: {e}")
                continue

        # 保存
        output_file = output_dir / f'esm2_af3_topk{top_k}_graphs.pkl'
        with open(output_file, 'wb') as f:
            pickle.dump(graphs, f)

        # 统计
        num_graphs = len(graphs)
        avg_edges = total_edges / num_graphs if num_graphs > 0 else 0
        avg_sparsity = total_sparsity / num_graphs if num_graphs > 0 else 0

        print(f"\nTop-K = {top_k} 统计:")
        print(f"  成功创建: {num_graphs} 个图")
        print(f"  平均边数: {avg_edges:.1f}")
        print(f"  平均稀疏度: {avg_sparsity:.2%}")
        print(f"  保存至: {output_file}")

        # 示例
        if num_graphs > 0:
            example = graphs[0]
            seq_len = example['seq_len']
            full_edges = seq_len * seq_len
            print(f"\n  示例: {example['sample_name']}")
            print(f"    序列长度: {seq_len}")
            print(f"    边数: {example['num_edges']} / {full_edges} (完整图)")
            print(f"    压缩比: {full_edges / example['num_edges']:.1f}x")
            print(f"    节点特征: {example['node_features'].shape}")
            print(f"    边特征: {example['edge_features'].shape}")


if __name__ == '__main__':
    main()
