#!/usr/bin/env python3
"""
从AF3 NPZ文件准备图数据

将蛋白质序列建模为图：
- 节点：每个残基，特征是single_embedding (384维)
- 边：全连接，边特征是pair_embedding (seq_len, seq_len, 128)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pickle


def load_af3_graph_from_npz(npz_path):
    """
    从AF3 NPZ文件加载图数据

    Args:
        npz_path: NPZ文件路径

    Returns:
        node_features: (seq_len, 384) - 节点特征
        edge_features: (seq_len, seq_len, 128) - 边特征
        seq_len: 序列长度
    """
    data = np.load(npz_path)

    # 节点特征：single embeddings
    node_features = data['single_embeddings']  # (seq_len, 384)

    # 边特征：pair embeddings
    edge_features = data['pair_embeddings']  # (seq_len, seq_len, 128)

    seq_len = node_features.shape[0]

    return node_features, edge_features, seq_len


def prepare_graph_dataset(npz_dir, activity_csv, output_path):
    """
    准备图数据集

    Args:
        npz_dir: AF3 NPZ文件目录
        activity_csv: 活性标签CSV
        output_path: 输出文件路径
    """
    npz_dir = Path(npz_dir)
    npz_files = list(npz_dir.glob('*.npz'))

    print(f"找到 {len(npz_files)} 个NPZ文件")

    # 加载活性标签
    activity_df = pd.read_csv(activity_csv)
    activity_dict = dict(zip(activity_df['Name'], activity_df['sensing_fold']))

    graph_data_list = []

    print("\n加载图数据...")
    for npz_file in tqdm(npz_files):
        # 提取名称，去掉 "_monomer_seed-1_embeddings" 后缀
        name = npz_file.stem.replace('_monomer_seed-1_embeddings', '')

        # 检查是否有活性标签
        if name not in activity_dict:
            continue  # 静默跳过（否则输出太多）

        # 加载图数据
        node_features, edge_features, seq_len = load_af3_graph_from_npz(npz_file)

        # 创建图数据字典
        graph_data = {
            'name': name,
            'node_features': node_features,  # (seq_len, 384)
            'edge_features': edge_features,  # (seq_len, seq_len, 128)
            'seq_len': seq_len,
            'label': activity_dict[name]
        }

        graph_data_list.append(graph_data)

    print(f"\n成功加载 {len(graph_data_list)} 个图")

    # 统计信息
    seq_lengths = [g['seq_len'] for g in graph_data_list]
    print(f"\n序列长度统计:")
    print(f"  最短: {min(seq_lengths)}")
    print(f"  最长: {max(seq_lengths)}")
    print(f"  平均: {np.mean(seq_lengths):.1f}")

    # 保存数据
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'wb') as f:
        pickle.dump(graph_data_list, f)

    print(f"\n图数据已保存到 {output_path}")

    # 保存名称列表
    names_df = pd.DataFrame({
        'name': [g['name'] for g in graph_data_list],
        'seq_len': [g['seq_len'] for g in graph_data_list],
        'label': [g['label'] for g in graph_data_list]
    })
    names_df.to_csv(output_path.parent / 'graph_info.csv', index=False)

    return graph_data_list


def main():
    print("=" * 70)
    print("准备AF3图数据")
    print("=" * 70)

    # NPZ文件目录
    npz_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')

    # 活性标签
    activity_csv = Path('../combined_AF3_ESM2/NTD_activity.csv')

    # 输出路径
    output_path = Path('data/af3_graph_data.pkl')

    if not npz_dir.exists():
        print(f"错误: NPZ目录不存在: {npz_dir}")
        return

    if not activity_csv.exists():
        print(f"错误: 活性标签文件不存在: {activity_csv}")
        return

    # 准备数据
    graph_data_list = prepare_graph_dataset(npz_dir, activity_csv, output_path)

    # 示例：查看第一个图
    print("\n" + "=" * 70)
    print("示例：第一个图的信息")
    print("=" * 70)

    first_graph = graph_data_list[0]
    print(f"名称: {first_graph['name']}")
    print(f"序列长度: {first_graph['seq_len']}")
    print(f"节点特征形状: {first_graph['node_features'].shape}")
    print(f"边特征形状: {first_graph['edge_features'].shape}")
    print(f"活性标签: {first_graph['label']:.3f}")

    print("\n" + "=" * 70)
    print("数据准备完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
