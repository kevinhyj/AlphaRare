"""
5-Fold集成预测10,874个候选序列的活性

使用Config 3 (MSE 0.85 + Ranking 0.15) 训练的5个fold模型进行集成预测
平均Spearman: 0.5476 ± 0.2038
最佳Fold: 0.7857

输出:
- 每个候选序列的平均预测值
- 5个fold预测的标准差(不确定性)
- 按预测值排序的结果
"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import torch
import pickle
import pandas as pd
from pathlib import Path
from optimized_gnn_models import OptimizedGNN
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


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
    """
    构建Top-K稀疏图

    策略:
    1. 保留序列邻边: i±1, i±2 (4条边/节点)
    2. 选择Top-K远程边: 基于L2 norm评分
    """
    seq_len = pair_embeddings.shape[0]

    # 计算所有边的L2 norm
    pair_norms = np.linalg.norm(pair_embeddings, axis=-1)

    # 存储选中的边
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

        # 排除自环和已选的邻边
        scores[i] = -np.inf
        for j in neighbors:
            scores[j] = -np.inf

        # 选择Top-K
        if k > 0:
            top_k_indices = np.argsort(scores)[-k:]
            for j in top_k_indices:
                if scores[j] > -np.inf:
                    edge_index_list.append([i, j])
                    edge_feature_list.append(pair_embeddings[i, j])

    if len(edge_index_list) == 0:
        # 至少保留一条自环边
        edge_index_list = [[0, 0]]
        edge_feature_list = [np.zeros(128)]

    edge_index = np.array(edge_index_list).T  # (2, num_edges)
    edge_features = np.array(edge_feature_list)  # (num_edges, 128)

    return edge_index, edge_features


def load_5fold_models(model_dir, device):
    """加载5个fold的模型"""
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

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        # v2模型checkpoint包含额外字段,需要提取model_state_dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model = model.to(device)
        model.eval()

        models.append(model)
        print(f"  Fold {fold_idx} 模型加载完成")

    return models


def predict_with_ensemble(models, esm2_emb, af3_pair_emb, k=8, device='cuda'):
    """
    使用5个fold模型进行集成预测

    返回:
        mean_pred: 平均预测值
        std_pred: 标准差(不确定性)
        all_preds: 5个fold的预测值列表
    """
    predictions = []

    # 构建Top-K稀疏图
    edge_index, edge_features = construct_topk_graph(af3_pair_emb, k=k)

    # 准备输入
    node_features = torch.FloatTensor(esm2_emb).unsqueeze(0).to(device)  # (1, seq_len, 1280)
    edge_index_tensor = torch.LongTensor(edge_index).unsqueeze(0).to(device)  # (1, 2, num_edges)
    edge_features_tensor = torch.FloatTensor(edge_features).unsqueeze(0).to(device)  # (1, num_edges, 128)
    num_edges_tensor = torch.LongTensor([edge_index.shape[1]]).to(device)

    # 每个fold预测
    for model in models:
        with torch.no_grad():
            pred = model(node_features, edge_index_tensor, edge_features_tensor, num_edges_tensor)
            predictions.append(pred.cpu().item())

    mean_pred = np.mean(predictions)
    std_pred = np.std(predictions)

    return mean_pred, std_pred, predictions


def main():
    print("=" * 80)
    print("5-Fold集成预测 - 10,874个候选序列")
    print("=" * 80)
    print()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    print()

    # 路径配置
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    model_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/seed42_hybrid_v2_mse85rank15_topk8')
    sequences_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')
    output_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction')

    # 加载候选序列信息
    print("加载候选序列信息...")
    df = pd.read_csv(sequences_csv)
    print(f"候选样本数: {len(df)}")
    print()

    # 加载5个fold模型
    print("加载5个fold模型...")
    print(f"模型配置: MSE 0.85 + Ranking 0.15")
    print(f"模型验证集性能:")
    print(f"  Fold 1: Spearman = 0.6667")
    print(f"  Fold 2: Spearman = 0.5714")
    print(f"  Fold 3: Spearman = 0.7857 ⭐")
    print(f"  Fold 4: Spearman = 0.5357")
    print(f"  Fold 5: Spearman = 0.1786")
    print(f"  平均:   Spearman = 0.5476 ± 0.2038")
    print()

    models = load_5fold_models(model_dir, device)
    print("✓ 所有模型加载完成!")
    print()

    # 开始预测
    print("开始5-Fold集成预测...")
    print(f"策略: Top-K=8 稀疏图")
    print()

    results = []
    failed_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="预测进度"):
        try:
            name = row['mutation_id']
            sequence = row['mutated_sequence']
            binder_length = len(sequence)

            # 加载ESM2 embedding
            esm2_file = esm2_dir / f"{name}.pt"
            if not esm2_file.exists():
                failed_count += 1
                continue

            esm2_emb = load_esm2_embedding(esm2_file, layer=32)

            # 加载AF3 pair embedding
            af3_file_name = f"{name.lower()}_monomer_seed-1_embeddings.npz"
            af3_file = af3_dir / af3_file_name
            if not af3_file.exists():
                failed_count += 1
                continue

            af3_pair_emb = load_af3_pair_embedding(af3_file, binder_length)

            # 5-Fold集成预测
            mean_pred, std_pred, all_preds = predict_with_ensemble(
                models, esm2_emb, af3_pair_emb, k=8, device=device
            )

            results.append({
                'mutation_id': name,
                'sequence': sequence,
                'predicted_activity': mean_pred,
                'prediction_std': std_pred,
                'fold1_pred': all_preds[0],
                'fold2_pred': all_preds[1],
                'fold3_pred': all_preds[2],
                'fold4_pred': all_preds[3],
                'fold5_pred': all_preds[4]
            })

        except Exception as e:
            if failed_count < 5:
                print(f"\n错误样本: {name if 'name' in locals() else 'unknown'}")
                print(f"错误信息: {e}")
            failed_count += 1
            continue

    print()
    print("=" * 80)
    print("预测完成!")
    print("=" * 80)
    print(f"成功预测: {len(results)} 个样本")
    print(f"失败: {failed_count} 个样本")
    print()

    # 转换为DataFrame
    results_df = pd.DataFrame(results)

    # 统计预测值
    print("预测值统计:")
    print(f"  范围: [{results_df['predicted_activity'].min():.4f}, {results_df['predicted_activity'].max():.4f}]")
    print(f"  均值: {results_df['predicted_activity'].mean():.4f}")
    print(f"  标准差: {results_df['predicted_activity'].std():.4f}")
    print(f"  中位数: {results_df['predicted_activity'].median():.4f}")
    print()

    print("不确定性统计 (5-fold标准差):")
    print(f"  范围: [{results_df['prediction_std'].min():.4f}, {results_df['prediction_std'].max():.4f}]")
    print(f"  均值: {results_df['prediction_std'].mean():.4f}")
    print()

    # 按预测值排序
    results_df_sorted = results_df.sort_values('predicted_activity', ascending=False).reset_index(drop=True)
    results_df_sorted.insert(0, 'rank', range(1, len(results_df_sorted) + 1))

    # 保存完整结果
    output_file = output_dir / 'ensemble_5fold_predictions_hybrid_v2_config3.csv'
    results_df_sorted.to_csv(output_file, index=False)
    print(f"✓ 完整结果已保存: {output_file}")

    # 保存Top 1000
    top1000_file = output_dir / 'ensemble_5fold_predictions_hybrid_v2_config3_top1000.csv'
    results_df_sorted.head(1000).to_csv(top1000_file, index=False)
    print(f"✓ Top 1000已保存: {top1000_file}")

    # 显示Top 50
    print()
    print("=" * 80)
    print("Top 50 预测结果")
    print("=" * 80)
    print()

    top50 = results_df_sorted.head(50)
    print(f"{'排名':<6} {'序列名称':<40} {'预测活性':<12} {'不确定性':<10}")
    print("-" * 80)
    for _, row in top50.iterrows():
        print(f"{row['rank']:<6} {row['mutation_id']:<40} {row['predicted_activity']:<12.4f} {row['prediction_std']:<10.4f}")

    print()
    print("=" * 80)
    print("预测任务完成!")
    print("=" * 80)


if __name__ == '__main__':
    main()
