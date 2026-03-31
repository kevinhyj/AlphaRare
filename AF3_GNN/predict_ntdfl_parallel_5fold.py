"""
5-Fold集成模型 + 并行GPU预测10,874个候选序列
每个fold在不同GPU上运行,加速预测
"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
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


def worker_predict_fold(fold_idx, device_id, candidate_indices, return_dict, model_dir,
                        candidates_dir, esm2_dir, af3_dir, df_candidates):
    """
    单个fold在指定GPU上进行预测

    Args:
        fold_idx: fold编号 (1-5)
        device_id: GPU编号 (0-4)
        candidate_indices: 该fold负责的候选序列索引列表
        return_dict: 共享字典,用于返回结果
        model_dir: 模型目录
        candidates_dir: 候选序列目录
        esm2_dir: ESM2 embedding目录
        af3_dir: AF3 embedding目录
        df_candidates: 候选序列DataFrame
    """
    device = torch.device(f'cuda:{device_id}')

    # 加载模型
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

    # 预测该fold负责的候选序列
    fold_results = {}

    for idx in tqdm(candidate_indices, desc=f'Fold {fold_idx} (GPU {device_id})', position=fold_idx-1):
        row = df_candidates.iloc[idx]
        name = row['Unnamed: 0']

        try:
            # 加载ESM2 embedding
            parts = name.rsplit('_', 1)
            if len(parts) == 2:
                name_upper = parts[0] + '_' + parts[1].upper()
            else:
                name_upper = name.upper()
            esm2_file = esm2_dir / f"{name_upper}.pt"
            esm2_emb = load_esm2_embedding(esm2_file, layer=32)
            seq_len = esm2_emb.shape[0]

            # 加载AF3 pair embedding
            af3_file = af3_dir / f"{name}_monomer_seed-1_embeddings.npz"
            af3_pair = load_af3_pair_embedding(af3_file, seq_len)

            # 构建Top-K=8图
            edge_index, edge_features = construct_topk_graph(af3_pair, k=8)
            num_edges = edge_index.shape[1]

            # 预测
            node_features_t = torch.FloatTensor(esm2_emb).unsqueeze(0).to(device)
            edge_index_t = torch.LongTensor(edge_index).unsqueeze(0).to(device)
            edge_features_t = torch.FloatTensor(edge_features).unsqueeze(0).to(device)
            num_edges_t = torch.LongTensor([num_edges]).to(device)

            with torch.no_grad():
                pred = model(node_features_t, edge_index_t, edge_features_t, num_edges_t)
                pred_value = pred.cpu().item()

            fold_results[idx] = {
                'name': name,
                f'fold{fold_idx}_pred': pred_value
            }

        except Exception as e:
            continue

    return_dict[fold_idx] = fold_results


def parallel_5fold_prediction(model_dir, candidates_dir, esm2_dir, af3_dir, df_candidates):
    """
    使用5个GPU并行运行5-fold预测
    每个fold在独立的GPU上运行,预测所有候选序列
    """
    num_candidates = len(df_candidates)

    # 每个fold预测所有候选序列
    all_indices = list(range(num_candidates))

    # 创建共享字典用于返回结果
    manager = mp.Manager()
    return_dict = manager.dict()

    # 创建5个进程,每个fold一个GPU
    processes = []
    for fold_idx in range(1, 6):
        device_id = fold_idx - 1  # GPU 0-4
        p = mp.Process(
            target=worker_predict_fold,
            args=(fold_idx, device_id, all_indices, return_dict,
                  model_dir, candidates_dir, esm2_dir, af3_dir, df_candidates)
        )
        processes.append(p)
        p.start()

    # 等待所有进程完成
    for p in processes:
        p.join()

    return dict(return_dict)


def main():
    print("="*80)
    print("+NTD_FL 5-Fold集成预测 (并行GPU)")
    print("="*80)

    # 检查GPU可用性
    num_gpus = torch.cuda.device_count()
    print(f"\n可用GPU数量: {num_gpus}")
    if num_gpus < 5:
        print(f"警告: 需要5个GPU进行并行预测,当前只有{num_gpus}个")
        print("将使用可用GPU循环分配...")

    for i in range(min(5, num_gpus)):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    # 设置多进程启动方法
    mp.set_start_method('spawn', force=True)

    # 路径配置
    model_dir = Path('results/ntdfl_seed42_hybrid_mse85rank15_topk8')
    candidates_dir = Path('../Candidates_Prediction')
    esm2_dir = candidates_dir / 'candidates_esm2_pt'
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')

    # 读取候选列表
    df_candidates = pd.read_csv(candidates_dir / 'candidates_10874_af3_embeddings.csv')
    print(f"\n候选序列数量: {len(df_candidates)}")

    print("\n开始并行5-Fold预测...")
    print("策略: 每个fold在独立GPU上预测所有候选序列")

    # 执行并行预测
    fold_results = parallel_5fold_prediction(
        model_dir, candidates_dir, esm2_dir, af3_dir, df_candidates
    )

    print("\n✓ 所有fold预测完成!")

    # 合并结果
    print("\n合并5-fold预测结果...")
    ensemble_results = []

    for idx in range(len(df_candidates)):
        name = df_candidates.iloc[idx]['Unnamed: 0']

        # 收集该样本在5个fold的预测
        fold_preds = []
        for fold_idx in range(1, 6):
            if idx in fold_results[fold_idx]:
                fold_preds.append(fold_results[fold_idx][idx][f'fold{fold_idx}_pred'])

        if len(fold_preds) > 0:
            mean_pred = np.mean(fold_preds)
            std_pred = np.std(fold_preds)

            result = {
                'name': name,
                'predicted_ntdfl': mean_pred,
                'prediction_std': std_pred
            }

            # 添加各fold的预测值
            for i, pred in enumerate(fold_preds, 1):
                result[f'fold{i}_pred'] = pred

            ensemble_results.append(result)

    print(f"✓ 成功预测 {len(ensemble_results)} 个候选序列")

    # 创建DataFrame并排序
    df_pred = pd.DataFrame(ensemble_results)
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

    print(f"\n不确定性统计 (5-fold标准差):")
    print(f"范围: [{df_pred['prediction_std'].min():.4f}, {df_pred['prediction_std'].max():.4f}]")
    print(f"均值: {df_pred['prediction_std'].mean():.4f}")

    # Top 10候选
    print("\n" + "="*80)
    print("Top 10 候选")
    print("="*80)
    for i, row in df_pred.head(10).iterrows():
        print(f"{row['rank']:3d}. {row['name']:<35} → {row['predicted_ntdfl']:8.1f} (±{row['prediction_std']:5.1f})")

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

    output_file = output_dir / 'ntdfl_predictions_5fold_ensemble_parallel.csv'
    df_pred.to_csv(output_file, index=False)
    print(f"✓ 完整预测: {output_file}")

    top1000_file = output_dir / 'ntdfl_predictions_5fold_top1000_parallel.csv'
    df_pred.head(1000).to_csv(top1000_file, index=False)
    print(f"✓ Top 1000: {top1000_file}")

    training_file = output_dir / 'ntdfl_training_samples_ranking_5fold_parallel.csv'
    training_samples.to_csv(training_file, index=False)
    print(f"✓ 训练样本排名: {training_file}")

    print("\n" + "="*80)
    print("预测完成！")
    print("="*80)


if __name__ == "__main__":
    main()
