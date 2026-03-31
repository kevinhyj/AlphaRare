"""
使用训练好的GNN模型预测10874个候选序列的活性

模型：单层ESM2 (layer 32, 1280D) + AF3 pair (128D) + 2层GNN + Top-K=8 + 注意力池化
性能：Mean Rho = 0.471 ± 0.264 (5-fold CV)
"""

import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

from gnn_models import AF3_GNN


def load_esm2_embedding(pt_file, layer=32):
    """从.pt文件加载ESM2 layer 32 embedding"""
    data = torch.load(pt_file, map_location='cpu')
    # data['representations'][32]: (seq_len, 1280)
    return data['representations'][layer].numpy()


def load_af3_pair_embedding(npz_file, binder_length):
    """
    从npz文件加载AF3 pair embedding并提取binder部分

    AF3预测的是binder+NTD复合物，需要提取binder-binder相互作用部分
    """
    data = np.load(npz_file)
    pair_embeddings = data['pair_embeddings']  # (complex_len, complex_len, 128)

    # 提取binder部分 (前binder_length残基)
    binder_pair = pair_embeddings[:binder_length, :binder_length, :]  # (binder_len, binder_len, 128)

    return binder_pair


def construct_topk_graph(pair_embeddings, k=8):
    """
    构建Top-K稀疏图（与训练时一致）

    选择每个残基pair embedding L2 norm最大的k个邻居
    """
    seq_len = pair_embeddings.shape[0]

    # 计算L2 norm作为边的重要性
    pair_norms = np.linalg.norm(pair_embeddings, axis=-1)  # (seq_len, seq_len)

    # 对每个节点选择top-k邻居
    edge_features_full = np.zeros((seq_len, seq_len, 128))

    for i in range(seq_len):
        scores = pair_norms[i].copy()
        scores[i] = -np.inf  # 排除自己

        # 选择top-k
        top_k_indices = np.argsort(scores)[-k:]

        for j in top_k_indices:
            if scores[j] > -np.inf:
                edge_features_full[i, j] = pair_embeddings[i, j]

    return edge_features_full


def predict_single_sample(model, esm2_emb, af3_pair_emb, k=8, device='cuda'):
    """预测单个样本"""
    # 构建Top-K图
    edge_features = construct_topk_graph(af3_pair_emb, k=k)

    # 转换为tensor并添加batch维度
    node_features = torch.FloatTensor(esm2_emb).unsqueeze(0).to(device)  # (1, seq_len, 1280)
    edge_features = torch.FloatTensor(edge_features).unsqueeze(0).to(device)  # (1, seq_len, seq_len, 128)

    # 预测
    with torch.no_grad():
        pred = model(node_features, edge_features)

    return pred.cpu().item()


def main():
    print("="*70)
    print("使用训练好的GNN模型预测10874个候选序列的活性")
    print("模型: ESM2 (layer 32) + AF3 pair + 2-layer GNN + Top-K=8 + Attention")
    print("="*70)

    # 路径配置
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    model_path = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/multimodal/ESM2_AF3Pair_GNN_fold1_best.pth')
    sequences_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')

    # 设备配置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n使用设备: {device}")

    # 加载模型
    print("加载训练好的GNN模型...")
    model = AF3_GNN(
        node_dim=1280,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.4,
        mlp_dims=[128, 64]
    )

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    print(f"✓ 模型加载成功: {model_path.name}")
    print(f"  - Node dim: 1280 (ESM2 layer 32)")
    print(f"  - Edge dim: 128 (AF3 pair)")
    print(f"  - Hidden dim: 256")
    print(f"  - GNN layers: 2")
    print(f"  - Top-K: 8")
    print(f"  - Pooling: Attention")

    # 读取序列信息
    df = pd.read_csv(sequences_csv)
    print(f"\n读取到 {len(df)} 个候选序列")

    # 预测所有样本
    predictions = []
    success_count = 0
    error_count = 0

    print("\n开始预测...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="GNN预测"):
        mutation_id = row['mutation_id']

        try:
            # ESM2文件名：大写后缀 (如100_91_6m3mpurple_MET1.pt)
            mutation_id_upper = '_'.join([
                mutation_id.split('_')[0],
                mutation_id.split('_')[1],
                mutation_id.split('_')[2],
                mutation_id.split('_')[-1].upper()
            ])

            # 加载ESM2 embedding
            esm2_file = esm2_dir / f"{mutation_id_upper}.pt"
            if not esm2_file.exists():
                esm2_file = esm2_dir / f"{mutation_id}.pt"
                if not esm2_file.exists():
                    raise FileNotFoundError(f"ESM2 file not found: {mutation_id}")

            esm2_emb = load_esm2_embedding(esm2_file, layer=32)

            # 获取binder长度
            binder_length = esm2_emb.shape[0]

            # 加载AF3 pair embedding
            # AF3文件名是小写格式
            mutation_id_lower = mutation_id.lower()
            af3_file = af3_dir / f"{mutation_id_lower}_monomer_seed-1_embeddings.npz"
            if not af3_file.exists():
                raise FileNotFoundError(f"AF3 file not found: {mutation_id_lower}")

            af3_pair_emb = load_af3_pair_embedding(af3_file, binder_length)

            # 预测
            pred = predict_single_sample(model, esm2_emb, af3_pair_emb, k=8, device=device)

            predictions.append({
                'Name': mutation_id,
                'Predicted_sensing_fold': pred
            })
            success_count += 1

        except Exception as e:
            if error_count < 5:  # 只打印前5个错误
                print(f"\n错误: {mutation_id}: {e}")
            error_count += 1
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
    if len(results_df) > 0:
        print(f"  预测值范围: [{results_df['Predicted_sensing_fold'].min():.4f}, {results_df['Predicted_sensing_fold'].max():.4f}]")
    print(f"  结果已保存: {output_file}")
    print("="*70)

    # 显示Top 20
    if len(results_df) > 0:
        print(f"\nTop 20 预测结果:")
        print(results_df.head(20)[['Rank', 'Name', 'Predicted_sensing_fold']].to_string(index=False))

    return results_df


if __name__ == '__main__':
    results_df = main()
