"""
使用5个fold模型的集成预测10874个候选序列的活性

模型：种子42训练的单层ESM2 (layer 32, 1280D) + AF3 pair (128D) + Top-K=8
集成方法：5个fold模型预测值的平均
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
    edge_features = torch.FloatTensor(edge_features).unsqueeze(0).to(device)

    # 构造edge_index
    seq_len = esm2_emb.shape[0]
    edge_index_list = []
    num_edges = 0

    for i in range(seq_len):
        for j in range(seq_len):
            if np.linalg.norm(edge_features[0, i, j].cpu().numpy()) > 0:
                edge_index_list.append([i, j])
                num_edges += 1

    if num_edges == 0:
        edge_index_list = [[0, 0]]
        num_edges = 1

    edge_index = torch.LongTensor(edge_index_list).T.unsqueeze(0).to(device)
    num_edges_tensor = torch.LongTensor([num_edges]).to(device)

    with torch.no_grad():
        pred = model(node_features, edge_index, edge_features, num_edges_tensor)

    return pred.cpu().item()


def predict_with_ensemble(models, esm2_emb, af3_pair_emb, k=8, device='cuda'):
    """使用模型集成预测（5个fold模型的平均）"""
    predictions = []

    for model in models:
        pred = predict_with_single_model(model, esm2_emb, af3_pair_emb, k, device)
        predictions.append(pred)

    return np.mean(predictions), np.std(predictions)


def main():
    print("="*70)
    print("使用5-fold模型集成预测10874个候选序列的活性")
    print("模型: 种子42, 单层ESM2 + AF3 pair + Top-K=8 + Attention")
    print("="*70)

    # 路径配置
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    model_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/seed42_single_layer_topk8')
    sequences_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')

    # 检查模型目录
    if not model_dir.exists():
        print(f"\n错误: 模型目录不存在: {model_dir}")
        print("请先运行 train_seed42_with_models.py 训练模型")
        return

    # 设备配置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n使用设备: {device}")

    # 加载5个fold模型
    print("\n加载5个fold模型...")
    models = []

    for fold_idx in range(1, 6):
        model_path = model_dir / f'fold{fold_idx}_best.pth'

        if not model_path.exists():
            print(f"错误: 模型文件不存在: {model_path}")
            return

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

        print(f"  ✓ Fold {fold_idx} 模型加载成功")

    print(f"\n成功加载 {len(models)} 个模型")

    # 读取序列信息
    df = pd.read_csv(sequences_csv)
    print(f"\n读取到 {len(df)} 个候选序列")

    # 预测所有样本
    predictions_mean = []
    predictions_std = []
    success_count = 0
    error_count = 0

    print("\n开始集成预测...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="集成预测"):
        mutation_id = row['mutation_id']

        try:
            # ESM2文件名处理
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
                predictions_mean.append(np.nan)
                predictions_std.append(np.nan)
                error_count += 1
                continue

            esm2_emb = load_esm2_embedding(esm2_file, layer=32)

            # 加载AF3 pair embedding (lowercase + _monomer_seed-1_embeddings.npz)
            af3_file = af3_dir / f"{mutation_id.lower()}_monomer_seed-1_embeddings.npz"
            if not af3_file.exists():
                predictions_mean.append(np.nan)
                predictions_std.append(np.nan)
                error_count += 1
                continue

            binder_length = esm2_emb.shape[0]
            af3_pair_emb = load_af3_pair_embedding(af3_file, binder_length)

            # 集成预测
            pred_mean, pred_std = predict_with_ensemble(
                models, esm2_emb, af3_pair_emb, k=8, device=device
            )

            predictions_mean.append(pred_mean)
            predictions_std.append(pred_std)
            success_count += 1

        except Exception as e:
            predictions_mean.append(np.nan)
            predictions_std.append(np.nan)
            error_count += 1

    # 保存结果
    df['Predicted_sensing_fold'] = predictions_mean
    df['Prediction_std'] = predictions_std
    df = df.dropna(subset=['Predicted_sensing_fold'])
    df = df.sort_values('Predicted_sensing_fold', ascending=False)
    df['Rank'] = range(1, len(df) + 1)

    output_file = Path('ensemble_predictions_seed42.csv')
    df[['Rank', 'mutation_id', 'Predicted_sensing_fold', 'Prediction_std']].to_csv(
        output_file, index=False
    )

    # 打印统计信息
    print("\n" + "="*70)
    print("预测完成!")
    print("="*70)
    print(f"\n成功预测: {success_count} 个")
    print(f"失败: {error_count} 个")
    print(f"\n预测值统计:")
    print(f"  最小值: {df['Predicted_sensing_fold'].min():.4f}")
    print(f"  最大值: {df['Predicted_sensing_fold'].max():.4f}")
    print(f"  平均值: {df['Predicted_sensing_fold'].mean():.4f}")
    print(f"  中位数: {df['Predicted_sensing_fold'].median():.4f}")
    print(f"  标准差: {df['Predicted_sensing_fold'].std():.4f}")
    print(f"\n模型间预测标准差统计:")
    print(f"  平均: {df['Prediction_std'].mean():.4f}")
    print(f"  最大: {df['Prediction_std'].max():.4f}")
    print(f"\n结果已保存至: {output_file}")
    print(f"\nTop 20:")
    print(df.head(20)[['Rank', 'mutation_id', 'Predicted_sensing_fold', 'Prediction_std']].to_string(index=False))


if __name__ == '__main__':
    main()
