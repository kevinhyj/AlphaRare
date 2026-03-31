"""
使用训练好的GNN模型预测10874个候选序列的活性

模型：ESM2 (layer 32) + AF3 pair + GNN + Top-K=8 + Attention pooling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, remove_self_loops
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


class EdgeConv(MessagePassing):
    """EdgeConv layer for graph neural networks"""
    def __init__(self, in_channels, out_channels):
        super(EdgeConv, self).__init__(aggr='max')
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self, x, edge_index, edge_attr=None):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        tmp = torch.cat([x_i, x_j - x_i], dim=1)
        return self.mlp(tmp)


class AttentionPooling(nn.Module):
    """Attention-based graph pooling"""
    def __init__(self, in_channels):
        super(AttentionPooling, self).__init__()
        self.att = nn.Linear(in_channels, 1)

    def forward(self, x):
        # x: (num_nodes, features)
        att_weights = torch.softmax(self.att(x), dim=0)  # (num_nodes, 1)
        return (x * att_weights).sum(dim=0)  # (features,)


class GNNModel(nn.Module):
    """GNN模型：ESM2 + AF3 pair + EdgeConv + Attention pooling"""
    def __init__(self, node_features=1280, edge_features=128, hidden_dim=256):
        super(GNNModel, self).__init__()

        # GNN layers
        self.conv1 = EdgeConv(node_features, hidden_dim)
        self.conv2 = EdgeConv(hidden_dim, hidden_dim)

        # Attention pooling
        self.pool = AttentionPooling(hidden_dim)

        # MLP for prediction
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x, edge_index, edge_attr, batch=None):
        # GNN layers
        x = self.conv1(x, edge_index, edge_attr)
        x = self.conv2(x, edge_index, edge_attr)

        # Attention pooling
        x = self.pool(x)

        # MLP prediction
        return self.mlp(x.unsqueeze(0)).squeeze()


def load_esm2_embedding(pt_file, layer=32):
    """从.pt文件加载ESM2 layer 32 embedding"""
    data = torch.load(pt_file, map_location='cpu')
    # data['representations'][32]: (seq_len, 1280)
    return data['representations'][layer].numpy()


def load_af3_pair_embedding(npz_file):
    """从npz文件加载AF3 pair embedding"""
    data = np.load(npz_file)
    # pair_embeddings: (seq_len, seq_len, 128)
    return data['pair_embeddings']


def construct_topk_graph(pair_embeddings, k=8):
    """
    构建Top-K稀疏图

    Args:
        pair_embeddings: (seq_len, seq_len, 128)
        k: 每个节点保留的top-k边

    Returns:
        edge_index: (2, num_edges)
        edge_features: (num_edges, 128)
    """
    seq_len = pair_embeddings.shape[0]

    # 计算每对节点的L2 norm作为重要性分数
    pair_norms = np.linalg.norm(pair_embeddings, axis=-1)  # (seq_len, seq_len)

    edge_index_list = []
    edge_features_list = []

    for i in range(seq_len):
        # 获取节点i的所有邻居分数（排除自己）
        scores = pair_norms[i].copy()
        scores[i] = -np.inf  # 排除自连接

        # 选择top-k邻居
        top_k_indices = np.argsort(scores)[-k:]

        for j in top_k_indices:
            if scores[j] > -np.inf:  # 确保是有效邻居
                edge_index_list.append([i, j])
                edge_features_list.append(pair_embeddings[i, j])

    if len(edge_index_list) == 0:
        # 如果没有边，创建自连接
        edge_index = np.array([[0], [0]])
        edge_features = pair_embeddings[0, 0:1]
    else:
        edge_index = np.array(edge_index_list).T  # (2, num_edges)
        edge_features = np.array(edge_features_list)  # (num_edges, 128)

    return edge_index, edge_features


def predict_single_sample(model, esm2_emb, af3_pair_emb, k=8, device='cuda'):
    """预测单个样本的活性"""
    # 构建图
    edge_index, edge_features = construct_topk_graph(af3_pair_emb, k=k)

    # 转换为tensor
    x = torch.FloatTensor(esm2_emb).to(device)  # (seq_len, 1280)
    edge_index = torch.LongTensor(edge_index).to(device)  # (2, num_edges)
    edge_attr = torch.FloatTensor(edge_features).to(device)  # (num_edges, 128)

    # 预测
    with torch.no_grad():
        pred = model(x, edge_index, edge_attr)

    return pred.cpu().item()


def main():
    print("="*70)
    print("使用GNN模型预测10874个候选序列的活性")
    print("模型: ESM2 + AF3 pair + GNN + Top-K=8 + Attention pooling")
    print("="*70)

    # 路径配置
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    model_path = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/multimodal/ESM2_AF3Pair_GNN_fold1_best.pth')
    sequences_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')

    # 加载模型
    print("\n加载训练好的GNN模型...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    model = GNNModel(node_features=1280, edge_features=128, hidden_dim=256)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"模型加载成功: {model_path.name}")

    # 读取序列信息
    df = pd.read_csv(sequences_csv)
    print(f"\n读取到 {len(df)} 个候选序列")

    # 预测所有样本
    predictions = []
    success_count = 0
    error_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="GNN预测"):
        mutation_id = row['mutation_id']

        try:
            # 文件名处理：将小写转大写（ESM提取时的命名）
            mutation_id_upper = '_'.join([
                mutation_id.split('_')[0],
                mutation_id.split('_')[1],
                mutation_id.split('_')[2],
                mutation_id.split('_')[-1].upper()
            ])

            # 加载ESM2 embedding
            esm2_file = esm2_dir / f"{mutation_id_upper}.pt"
            if not esm2_file.exists():
                # 尝试原始名称
                esm2_file = esm2_dir / f"{mutation_id}.pt"

            esm2_emb = load_esm2_embedding(esm2_file, layer=32)

            # 加载AF3 pair embedding
            af3_file = af3_dir / f"{mutation_id}_monomer_seed-1_embeddings.npz"
            af3_pair_emb = load_af3_pair_embedding(af3_file)

            # 预测
            pred = predict_single_sample(model, esm2_emb, af3_pair_emb, k=8, device=device)

            predictions.append({
                'Name': mutation_id,
                'Predicted_sensing_fold': pred
            })
            success_count += 1

        except Exception as e:
            print(f"\n错误: {mutation_id}: {e}")
            error_count += 1
            # 使用NaN标记失败的样本
            predictions.append({
                'Name': mutation_id,
                'Predicted_sensing_fold': np.nan
            })

    # 创建结果DataFrame
    results_df = pd.DataFrame(predictions)

    # 移除失败的样本
    results_df = results_df.dropna()

    # 按预测值降序排序
    results_df = results_df.sort_values('Predicted_sensing_fold', ascending=False)
    results_df['Rank'] = range(1, len(results_df) + 1)

    # 保存结果
    output_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/gnn_predictions_10874.csv')
    results_df.to_csv(output_file, index=False)

    print(f"\n" + "="*70)
    print(f"预测完成!")
    print(f"  成功: {success_count}/{len(df)}")
    print(f"  失败: {error_count}/{len(df)}")
    print(f"  预测值范围: [{results_df['Predicted_sensing_fold'].min():.4f}, {results_df['Predicted_sensing_fold'].max():.4f}]")
    print(f"  结果已保存: {output_file}")
    print("="*70)

    # 显示Top 10
    print(f"\nTop 10 预测结果:")
    print(results_df.head(10)[['Rank', 'Name', 'Predicted_sensing_fold']].to_string(index=False))


if __name__ == '__main__':
    main()
