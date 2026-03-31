"""
使用训练好的+NTD_FL模型预测10,874个候选序列
并分析36个训练样本的排名百分位
"""

import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy.stats import spearmanr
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


def load_best_fold_model(model_dir, device, fold_idx=2):
    """加载最佳fold模型 (Fold 2: Spearman=0.7500)"""
    model_path = model_dir / f'fold{fold_idx}_best.pth'

    model = OptimizedGNN(
        num_esm2_layers=1,
        esm2_dim=1280,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.3,
        use_scalar_mix=False
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model


def predict_candidate(model, node_features, edge_index, edge_features, num_edges, device):
    """使用最佳fold模型进行预测"""
    node_features_t = torch.FloatTensor(node_features).unsqueeze(0).to(device)
    edge_index_t = torch.LongTensor(edge_index).unsqueeze(0).to(device)
    edge_features_t = torch.FloatTensor(edge_features).unsqueeze(0).to(device)
    num_edges_t = torch.LongTensor([num_edges]).to(device)

    with torch.no_grad():
        pred = model(node_features_t, edge_index_t, edge_features_t, num_edges_t)
        pred_value = pred.cpu().item()

    return pred_value


def main():
    print("="*80)
    print("+NTD_FL候选序列预测 (最佳Fold 2)")
    print("="*80)

    device = torch.device('cuda:0')

    # 加载模型
    print("\n加载+NTD_FL最佳模型 (Fold 2: Spearman=0.7500)...")
    model_dir = Path('results/ntdfl_seed42_hybrid_mse85rank15_topk8')
    model = load_best_fold_model(model_dir, device, fold_idx=2)
    print(f"✓ Fold 2模型加载完成")

    # 读取候选列表
    candidates_dir = Path('../Candidates_Prediction')
    df_candidates = pd.read_csv(candidates_dir / 'candidates_10874_af3_embeddings.csv')
    print(f"\n候选序列数量: {len(df_candidates)}")

    # 准备预测
    esm2_dir = candidates_dir / 'candidates_esm2_pt'
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')

    print(f"\n开始预测...")
    results = []

    for idx, row in tqdm(df_candidates.iterrows(), total=len(df_candidates), desc="预测进度"):
        name = row['Unnamed: 0']  # 序列名在第一列

        try:
            # 加载ESM2 embedding (文件名中氨基酸是大写)
            # 需要将name中的氨基酸部分大写
            parts = name.rsplit('_', 1)  # 按最后一个下划线分割
            if len(parts) == 2:
                name_upper = parts[0] + '_' + parts[1].upper()
            else:
                name_upper = name.upper()
            esm2_file = esm2_dir / f"{name_upper}.pt"
            esm2_emb = load_esm2_embedding(esm2_file, layer=32)
            seq_len = esm2_emb.shape[0]

            # 加载AF3 pair embedding (文件名小写,有后缀)
            af3_file = af3_dir / f"{name}_monomer_seed-1_embeddings.npz"
            af3_pair = load_af3_pair_embedding(af3_file, seq_len)

            # 构建Top-K=8图
            edge_index, edge_features = construct_topk_graph(af3_pair, k=8)
            num_edges = edge_index.shape[1]

            # 最佳fold预测
            pred_value = predict_candidate(
                model, esm2_emb, edge_index, edge_features, num_edges, device
            )

            results.append({
                'name': name,
                'predicted_ntdfl': pred_value
            })

        except Exception as e:
            print(f"\n警告: {name} 预测失败: {e}")
            continue

    print(f"\n✓ 成功预测 {len(results)} 个候选序列")

    # 创建DataFrame并排序
    df_pred = pd.DataFrame(results)
    df_pred = df_pred.sort_values('predicted_ntdfl', ascending=False).reset_index(drop=True)
    df_pred['rank'] = df_pred.index + 1
    df_pred['percentile'] = (df_pred['rank'] / len(df_pred) * 100).round(2)

    # 预测统计
    print("\n" + "="*80)
    print("预测统计")
    print("="*80)
    print(f"预测+NTD_FL范围: [{df_pred['predicted_ntdfl'].min():.1f}, {df_pred['predicted_ntdfl'].max():.1f}]")
    print(f"预测范围: {df_pred['predicted_ntdfl'].max() - df_pred['predicted_ntdfl'].min():.1f}")
    print(f"均值: {df_pred['predicted_ntdfl'].mean():.1f}")
    print(f"标准差: {df_pred['predicted_ntdfl'].std():.1f}")
    print(f"中位数: {df_pred['predicted_ntdfl'].median():.1f}")

    # Top 10候选
    print("\n" + "="*80)
    print("Top 10 候选")
    print("="*80)
    for i, row in df_pred.head(10).iterrows():
        print(f"{row['rank']:3d}. {row['name']:<35} → {row['predicted_ntdfl']:8.1f}")

    # 分析36个训练样本的排名
    print("\n" + "="*80)
    print("36个训练样本的排名分析")
    print("="*80)

    activity_df = pd.read_csv('../NTD_activity.csv')
    training_samples = df_pred[df_pred['name'].isin(activity_df['Name'])].copy()
    training_samples = training_samples.merge(
        activity_df[['Name', '+NTD_FL', 'sensing_fold']],
        left_on='name',
        right_on='Name'
    )

    print(f"\n在候选中找到 {len(training_samples)} 个训练样本")

    # Spearman相关性
    rho, pval = spearmanr(training_samples['+NTD_FL'], training_samples['predicted_ntdfl'])
    print(f"预测 vs 真实 Spearman: {rho:.4f} (p={pval:.4e})")

    # 按真实+NTD_FL排序
    training_samples = training_samples.sort_values('+NTD_FL', ascending=False)

    print("\n" + "-"*110)
    print(f"{'#':<4} {'Name':<30} {'真实+NTD_FL':<13} {'预测+NTD_FL':<13} {'排名':<8} {'百分位':<10} {'sensing_fold':<8}")
    print("-"*110)

    for i, (idx, row) in enumerate(training_samples.iterrows(), 1):
        print(f"{i:<4} {row['name']:<30} {row['+NTD_FL']:<13.1f} {row['predicted_ntdfl']:<13.1f} "
              f"{row['rank']:<8} {row['percentile']:<10.2f}% {row['sensing_fold']:<8.2f}")

    # 百分位统计
    print("\n" + "="*80)
    print("百分位统计")
    print("="*80)
    percentiles = training_samples['percentile'].values
    print(f"平均百分位: {np.mean(percentiles):.2f}%")
    print(f"中位数百分位: {np.median(percentiles):.2f}%")
    print(f"标准差: {np.std(percentiles):.2f}%")
    print(f"最佳排名: {training_samples['rank'].min()} ({training_samples['percentile'].min():.2f}%)")
    print(f"最差排名: {training_samples['rank'].max()} ({training_samples['percentile'].max():.2f}%)")

    # 按+NTD_FL值分组
    print("\n" + "="*80)
    print("按真实+NTD_FL值分组的排名分析")
    print("="*80)

    q75 = training_samples['+NTD_FL'].quantile(0.75)
    q25 = training_samples['+NTD_FL'].quantile(0.25)

    high = training_samples[training_samples['+NTD_FL'] >= q75]
    medium = training_samples[(training_samples['+NTD_FL'] >= q25) & (training_samples['+NTD_FL'] < q75)]
    low = training_samples[training_samples['+NTD_FL'] < q25]

    print(f"\n高+NTD_FL组 (≥{q75:.0f}, n={len(high)}):")
    print(f"  平均百分位: {high['percentile'].mean():.2f}%")
    print(f"  平均排名: {high['rank'].mean():.0f} / {len(df_pred)}")

    print(f"\n中+NTD_FL组 ({q25:.0f}-{q75:.0f}, n={len(medium)}):")
    print(f"  平均百分位: {medium['percentile'].mean():.2f}%")
    print(f"  平均排名: {medium['rank'].mean():.0f} / {len(df_pred)}")

    print(f"\n低+NTD_FL组 (<{q25:.0f}, n={len(low)}):")
    print(f"  平均百分位: {low['percentile'].mean():.2f}%")
    print(f"  平均排名: {low['rank'].mean():.0f} / {len(df_pred)}")

    # 富集率分析
    print("\n" + "="*80)
    print("富集率分析")
    print("="*80)

    for top_pct in [1, 5, 10, 20, 50]:
        top_k = int(len(df_pred) * top_pct / 100)
        n_in_topk = len(training_samples[training_samples['rank'] <= top_k])
        enrichment = (n_in_topk / len(training_samples)) / (top_pct / 100)

        print(f"Top {top_pct:2d}% ({top_k:5d}个): "
              f"{n_in_topk:2d}/{len(training_samples)} 训练样本 "
              f"({n_in_topk/len(training_samples)*100:5.1f}%) - "
              f"富集: {enrichment:.2f}x")

    # 保存结果
    print("\n" + "="*80)
    print("保存结果")
    print("="*80)

    output_dir = Path('../Candidates_Prediction')

    output_file = output_dir / 'ntdfl_predictions_5fold_ensemble.csv'
    df_pred.to_csv(output_file, index=False)
    print(f"✓ 完整预测: {output_file}")

    top1000_file = output_dir / 'ntdfl_predictions_top1000.csv'
    df_pred.head(1000).to_csv(top1000_file, index=False)
    print(f"✓ Top 1000: {top1000_file}")

    training_file = output_dir / 'ntdfl_training_samples_ranking.csv'
    training_samples.to_csv(training_file, index=False)
    print(f"✓ 训练样本排名: {training_file}")

    print("\n" + "="*80)
    print("预测完成！")
    print("="*80)

if __name__ == "__main__":
    main()
