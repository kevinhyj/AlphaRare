"""
准备所有图数据变体

支持：
1. 完整图 vs Top-K稀疏图
2. 单层ESM2 vs 多层ESM2
3. 自动包含活性标签

作者：Claude Code
日期：2025-11-11
"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pickle


def load_esm2_multilayer(sample_name, esm2_dir):
    """
    加载ESM2多层embeddings

    Returns:
        layers_dict: {layer_idx: (seq_len, 1280)}
    """
    esm2_path = Path(esm2_dir) / f"{sample_name}.npz"
    if not esm2_path.exists():
        return None

    data = np.load(esm2_path)
    layers = {}
    for key in data.keys():
        if key.startswith('layer_'):
            layer_idx = int(key.split('_')[1])
            layers[layer_idx] = data[key]

    return layers


def load_af3_embeddings(sample_name, af3_dir):
    """
    加载AF3 embeddings

    Returns:
        single: (seq_len, 384)
        pair: (seq_len, seq_len, 128)
    """
    af3_path = Path(af3_dir) / f"{sample_name}_monomer_seed-1_embeddings.npz"
    if not af3_path.exists():
        return None, None

    data = np.load(af3_path)
    return data['single_embeddings'], data['pair_embeddings']


def select_topk_edges(pair_emb, k=12, neighbor_range=2):
    """
    选择Top-K边 (序列邻边 + 远程边)

    Returns:
        edge_index: (2, num_edges)
        edge_features: (num_edges, 128)
    """
    seq_len = pair_emb.shape[0]
    edge_scores = np.linalg.norm(pair_emb, axis=-1)

    edge_list = []
    edge_feat_list = []

    for i in range(seq_len):
        selected_neighbors = set()

        # 序列邻边
        for offset in range(-neighbor_range, neighbor_range + 1):
            if offset == 0:
                continue
            j = i + offset
            if 0 <= j < seq_len:
                selected_neighbors.add(j)
                edge_list.append([i, j])
                edge_feat_list.append(pair_emb[i, j])

        # Top-K远程边
        scores_i = edge_scores[i].copy()
        scores_i[i] = -np.inf
        for neighbor in selected_neighbors:
            scores_i[neighbor] = -np.inf

        topk_indices = np.argsort(scores_i)[-k:][::-1]
        for j in topk_indices:
            if scores_i[j] > -np.inf:
                edge_list.append([i, j])
                edge_feat_list.append(pair_emb[i, j])

    if len(edge_list) == 0:
        return np.array([[], []], dtype=np.int64), np.array([])

    edge_index = np.array(edge_list).T
    edge_features = np.array(edge_feat_list)

    return edge_index, edge_features


def prepare_graph_data(
    activity_df,
    esm2_dir,
    af3_dir,
    use_multilayer=True,
    use_topk=False,
    top_k=12,
    output_path=None
):
    """
    准备图数据

    Args:
        activity_df: 包含Name和sensing_fold的DataFrame
        esm2_dir: ESM2 embeddings目录
        af3_dir: AF3 NPZ目录
        use_multilayer: 是否使用多层ESM2（否则只用layer 32）
        use_topk: 是否使用Top-K稀疏边（否则完整图）
        top_k: 保留的远程边数量
        output_path: 保存路径

    Returns:
        graph_data_list: list of graph dicts
    """
    activity_dict = dict(zip(activity_df['Name'], activity_df['sensing_fold']))

    graph_data_list = []

    desc = f"{'多层' if use_multilayer else '单层'}ESM2 + {'TopK' if use_topk else '完整'}图"

    for name in tqdm(activity_dict.keys(), desc=desc):
        # 加载ESM2
        esm2_layers = load_esm2_multilayer(name, esm2_dir)
        if esm2_layers is None:
            print(f"警告: {name} 缺少ESM2 embeddings")
            continue

        # 加载AF3
        af3_single, af3_pair = load_af3_embeddings(name, af3_dir)
        if af3_single is None:
            print(f"警告: {name} 缺少AF3 embeddings")
            continue

        # 获取ESM2节点特征
        if use_multilayer:
            # 多层: 堆叠所有层 (seq_len, num_layers, 1280)
            layer_indices = sorted(esm2_layers.keys())
            esm2_node = np.stack([esm2_layers[idx] for idx in layer_indices], axis=1)
        else:
            # 单层: 只用最后一层 (seq_len, 1280)
            max_layer = max(esm2_layers.keys())
            esm2_node = esm2_layers[max_layer]

        # 长度对齐 - 修复AF3标签对齐问题
        # AF3序列比ESM2长18个残基（N端表达标签: His-tag + TEV site）
        esm2_len = esm2_node.shape[0]
        af3_len = af3_pair.shape[0]

        TAG_LENGTH = 18  # N端标签长度

        if esm2_len != af3_len:
            diff = af3_len - esm2_len

            if diff == TAG_LENGTH:
                # 标准情况：AF3比ESM2长18残基（N端标签）
                # 跳过AF3的前18个残基来对齐
                af3_pair = af3_pair[TAG_LENGTH:, TAG_LENGTH:, :]

                # 验证对齐后长度匹配
                if af3_pair.shape[0] != esm2_len:
                    print(f"警告: {name} 对齐后长度仍不匹配: ESM2={esm2_len}, AF3={af3_pair.shape[0]}")
                    continue
            else:
                # 非标准情况：使用旧的截断方法（降级方案）
                print(f"警告: {name} 长度差异异常: ESM2={esm2_len}, AF3={af3_len}, diff={diff} (期望18)")
                min_len = min(esm2_len, af3_len)
                esm2_node = esm2_node[:min_len]
                af3_pair = af3_pair[:min_len, :min_len, :]

        seq_len = esm2_node.shape[0]

        # 准备边数据
        if use_topk:
            # Top-K稀疏图
            edge_index, edge_features = select_topk_edges(af3_pair, k=top_k)
            num_edges = edge_index.shape[1]
            sparsity = 1.0 - (num_edges / (seq_len * seq_len))
        else:
            # 完整图
            edge_index = None  # 完整图不需要edge_index
            edge_features = af3_pair  # (seq_len, seq_len, 128)
            num_edges = seq_len * seq_len
            sparsity = 0.0

        # 构建图数据
        graph_data = {
            'name': name,
            'node_features': esm2_node,  # (seq_len, 1280) or (seq_len, num_layers, 1280)
            'edge_index': edge_index,     # (2, num_edges) or None
            'edge_features': edge_features,  # (num_edges, 128) or (seq_len, seq_len, 128)
            'seq_len': seq_len,
            'num_edges': num_edges,
            'sparsity': sparsity,
            'label': activity_dict[name],
            'use_multilayer': use_multilayer,
            'use_topk': use_topk,
            'top_k': top_k if use_topk else None
        }

        graph_data_list.append(graph_data)

    print(f"\n成功创建 {len(graph_data_list)} 个图")
    print(f"  平均序列长度: {np.mean([g['seq_len'] for g in graph_data_list]):.1f}")
    print(f"  平均边数: {np.mean([g['num_edges'] for g in graph_data_list]):.1f}")
    if use_topk:
        print(f"  平均稀疏度: {np.mean([g['sparsity'] for g in graph_data_list]):.2%}")

    # 保存
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(graph_data_list, f)

        print(f"  已保存到: {output_path}")

    return graph_data_list


def main():
    """
    准备所有图数据变体
    """
    print("=" * 70)
    print("准备图数据 - 所有变体")
    print("=" * 70)

    # 路径配置
    activity_csv = Path('../NTD_activity.csv')
    esm2_dir = Path('../ESM2_only/esm2_multilayer_embeddings')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    output_base = Path('data')
    output_base.mkdir(parents=True, exist_ok=True)

    # 加载活性标签
    activity_df = pd.read_csv(activity_csv)
    print(f"\n读取 {len(activity_df)} 个训练样本\n")

    # ========== 变体1: 单层ESM2 + 完整图 ==========
    print("\n" + "=" * 70)
    print("变体1: 单层ESM2 (layer 32) + 完整图")
    print("=" * 70)

    data1 = prepare_graph_data(
        activity_df, esm2_dir, af3_dir,
        use_multilayer=False,
        use_topk=False,
        output_path=output_base / 'single_layer_full_graph.pkl'
    )

    # ========== 变体2: 多层ESM2 + 完整图 ==========
    print("\n" + "=" * 70)
    print("变体2: 多层ESM2 (layers 25-32) + 完整图")
    print("=" * 70)

    data2 = prepare_graph_data(
        activity_df, esm2_dir, af3_dir,
        use_multilayer=True,
        use_topk=False,
        output_path=output_base / 'multilayer_full_graph.pkl'
    )

    # ========== 变体3-6: 多层ESM2 + Top-K稀疏图 ==========
    for k in [8, 12, 16, 24]:
        print("\n" + "=" * 70)
        print(f"变体: 多层ESM2 (layers 25-32) + Top-K={k} 稀疏图")
        print("=" * 70)

        prepare_graph_data(
            activity_df, esm2_dir, af3_dir,
            use_multilayer=True,
            use_topk=True,
            top_k=k,
            output_path=output_base / f'multilayer_topk{k}_graph.pkl'
        )

    # ========== 变体7-10: 单层ESM2 + Top-K稀疏图 ==========
    for k in [8, 12, 16, 24]:
        print("\n" + "=" * 70)
        print(f"变体: 单层ESM2 (layer 32) + Top-K={k} 稀疏图")
        print("=" * 70)

        prepare_graph_data(
            activity_df, esm2_dir, af3_dir,
            use_multilayer=False,
            use_topk=True,
            top_k=k,
            output_path=output_base / f'single_layer_topk{k}_graph.pkl'
        )

    print("\n" + "=" * 70)
    print("所有图数据准备完成！")
    print("=" * 70)

    # 列出所有生成的文件
    pkl_files = sorted(output_base.glob('*.pkl'))
    print(f"\n生成了 {len(pkl_files)} 个数据文件:")
    for f in pkl_files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name:40s} {size_mb:6.2f} MB")


if __name__ == '__main__':
    main()
