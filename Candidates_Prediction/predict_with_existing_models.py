"""
使用optimized_experiments中已有的5个fold模型进行集成预测
测试预测值分布
"""

import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

from optimized_gnn_models import OptimizedGNN


def load_esm2_embedding(pt_file, layer=32):
    """从.pt文件加载ESM2 layer 32 embedding"""
    data = torch.load(pt_file, map_location='cpu')
    return data['representations'][layer].numpy()


def load_af3_pair_embedding(npz_file, binder_length):
    """从npz文件加载AF3 pair embedding并提取binder部分"""
    data = np.load(npz_file)
    pair_embeddings = data['pair_embeddings']
    binder_pair = pair_embeddings[:binder_length, :binder_length, :]
    return binder_pair


def construct_topk_graph(pair_embeddings, k=8):
    """构建Top-K稀疏图"""
    seq_len = pair_embeddings.shape[0]
    pair_norms = np.linalg.norm(pair_embeddings, axis=-1)
    edge_features_full = np.zeros((seq_len, seq_len, 128))

    for i in range(seq_len):
        scores = pair_norms[i].copy()
        scores[i] = -np.inf
        top_k_indices = np.argsort(scores)[-k:]
        for j in top_k_indices:
            if scores[j] > -np.inf:
                edge_features_full[i, j] = pair_embeddings[i, j]

    return edge_features_full


def predict_with_single_model(model, esm2_emb, af3_pair_emb, k=8, device='cuda'):
    """使用单个模型预测"""
    edge_features = construct_topk_graph(af3_pair_emb, k=k)
    node_features = torch.FloatTensor(esm2_emb).unsqueeze(0).to(device)
    edge_features_tensor = torch.FloatTensor(edge_features).unsqueeze(0).to(device)

    seq_len = esm2_emb.shape[0]
    edge_index_list = []
    for i in range(seq_len):
        for j in range(seq_len):
            if np.linalg.norm(edge_features[i, j]) > 0:
                edge_index_list.append([i, j])

    if len(edge_index_list) == 0:
        edge_index_list = [[0, 0]]

    edge_index = torch.LongTensor(edge_index_list).T.unsqueeze(0).to(device)
    num_edges = torch.LongTensor([len(edge_index_list)]).to(device)

    with torch.no_grad():
        pred = model(node_features, edge_index, edge_features_tensor, num_edges)

    return pred.cpu().item()


def main():
    print("="*70)
    print("使用已有模型进行集成预测（测试预测值分布）")
    print("="*70)

    # 路径配置
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    model_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/optimized_experiments/single_layer_topk8')
    sequences_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}\n")

    # 加载5个fold模型
    print("加载5个fold模型...")
    models = []

    for fold_idx in range(1, 6):
        model_path = model_dir / f'fold{fold_idx}_best.pth'
        model = OptimizedGNN(
            num_esm2_layers=1,
            esm2_dim=1280,
            edge_dim=128,
            hidden_dim=256,
            num_gnn_layers=2,
            dropout=0.3,
            use_scalar_mix=False
        )
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
        model = model.to(device)
        model.eval()
        models.append(model)
        print(f"  ✓ Fold {fold_idx}")

    # 读取序列
    df = pd.read_csv(sequences_csv)
    print(f"\n预测 {len(df)} 个候选序列...\n")

    # 预测
    predictions_mean = []
    predictions_std = []
    success_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="集成预测"):
        mutation_id = row['mutation_id']

        try:
            mutation_id_upper = '_'.join([
                mutation_id.split('_')[0],
                mutation_id.split('_')[1],
                mutation_id.split('_')[2],
                mutation_id.split('_')[-1].upper()
            ])

            esm2_file = esm2_dir / f"{mutation_id_upper}.pt"
            if not esm2_file.exists():
                esm2_file = esm2_dir / f"{mutation_id}.pt"
            if not esm2_file.exists():
                predictions_mean.append(np.nan)
                predictions_std.append(np.nan)
                continue

            esm2_emb = load_esm2_embedding(esm2_file, layer=32)

            # AF3文件名格式：lowercase + _monomer_seed-1_embeddings.npz
            af3_file = af3_dir / f"{mutation_id.lower()}_monomer_seed-1_embeddings.npz"
            if not af3_file.exists():
                predictions_mean.append(np.nan)
                predictions_std.append(np.nan)
                continue

            binder_length = esm2_emb.shape[0]
            af3_pair_emb = load_af3_pair_embedding(af3_file, binder_length)

            # 集成预测
            preds = []
            for model in models:
                pred = predict_with_single_model(model, esm2_emb, af3_pair_emb, k=8, device=device)
                preds.append(pred)

            predictions_mean.append(np.mean(preds))
            predictions_std.append(np.std(preds))
            success_count += 1

        except Exception as e:
            if idx < 5:  # 只打印前5个错误
                print(f"Error for {mutation_id}: {type(e).__name__}: {str(e)}")
            predictions_mean.append(np.nan)
            predictions_std.append(np.nan)

    # 保存结果
    df['Predicted_sensing_fold'] = predictions_mean
    df['Prediction_std'] = predictions_std
    df = df.dropna(subset=['Predicted_sensing_fold'])
    df = df.sort_values('Predicted_sensing_fold', ascending=False)
    df['Rank'] = range(1, len(df) + 1)

    output_file = Path('existing_models_predictions.csv')
    df[['Rank', 'mutation_id', 'Predicted_sensing_fold', 'Prediction_std']].to_csv(output_file, index=False)

    # 统计
    print("\n" + "="*70)
    print("预测完成!")
    print("="*70)
    print(f"\n成功预测: {success_count} 个")
    print(f"\n预测值统计:")
    print(f"  最小值: {df['Predicted_sensing_fold'].min():.4f}")
    print(f"  最大值: {df['Predicted_sensing_fold'].max():.4f}")
    print(f"  平均值: {df['Predicted_sensing_fold'].mean():.4f}")
    print(f"  中位数: {df['Predicted_sensing_fold'].median():.4f}")
    print(f"  标准差: {df['Predicted_sensing_fold'].std():.4f}")
    print(f"  范围: {df['Predicted_sensing_fold'].max() - df['Predicted_sensing_fold'].min():.4f}")
    print(f"\nTop 20:")
    print(df.head(20)[['Rank', 'mutation_id', 'Predicted_sensing_fold']].to_string(index=False))
    print(f"\n结果已保存至: {output_file}")


if __name__ == '__main__':
    main()
