"""
使用 CHD 5折集成模型预测候选序列
支持边预测边写入，中间结果保存，断点续传

命令行参数:
    --seed: 随机种子
    --gpu: GPU编号
    --save_interval: 每多少样本保存一次中间结果 (默认1000)
"""

import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy.stats import spearmanr
import sys
import warnings
import time
import os
import pickle
from datetime import datetime, timedelta
from tqdm import tqdm

warnings.filterwarnings('ignore')
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

from optimized_gnn_models import OptimizedGNN


def load_boltz2_embeddings(npz_file, binder_length):
    """从Boltz2文件加载embeddings并提取binder部分"""
    data = np.load(npz_file)
    single_emb = data['s'][0, :binder_length, :]
    pair_emb = data['z'][0, :binder_length, :binder_length, :]
    return single_emb, pair_emb


def construct_topk_graph(pair_embeddings, k=8):
    """构建Top-K=8稀疏图"""
    seq_len = pair_embeddings.shape[0]
    pair_norms = np.linalg.norm(pair_embeddings, axis=-1)

    edge_index_list = []
    edge_feature_list = []

    for i in range(seq_len):
        neighbors = []
        for offset in [-2, -1, 1, 2]:
            j = i + offset
            if 0 <= j < seq_len:
                neighbors.append(j)
                edge_index_list.append([i, j])
                edge_feature_list.append(pair_embeddings[i, j])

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


def predict_single_sample(models, node_features, edge_index, edge_features, num_edges, device):
    """使用5折模型集成预测"""
    predictions = []

    node_features_t = torch.FloatTensor(node_features).unsqueeze(0).to(device)
    edge_index_t = torch.LongTensor(edge_index).unsqueeze(0).to(device)
    edge_features_t = torch.FloatTensor(edge_features).unsqueeze(0).to(device)
    num_edges_t = torch.LongTensor([num_edges]).to(device)

    for model in models:
        model.eval()
        with torch.no_grad():
            pred = model(node_features_t, edge_index_t, edge_features_t, num_edges_t)
            predictions.append(pred.cpu().item())

    return np.mean(predictions), np.std(predictions), predictions


def main():
    parser = argparse.ArgumentParser(description='预测CHD候选序列')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--gpu', type=int, default=0, help='GPU编号')
    parser.add_argument('--save_interval', type=int, default=1000, help='每多少样本保存一次中间结果')

    args = parser.parse_args()

    node_dim = 384
    save_interval = args.save_interval

    print("="*80)
    print(f"CHD 候选序列预测 (优化日志版)")
    print("="*80)
    print(f"节点特征: Boltz2 single ({node_dim}D)")
    print(f"种子: {args.seed}")
    print(f"GPU: {args.gpu}")
    print(f"保存间隔: {save_interval} 样本")
    print("="*80)

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}')
    print(f"\n使用设备: {device}")

    # 加载5折模型
    model_dir = Path(f'results/chd_boltz2_single_seed{args.seed}')
    print(f"正在加载模型...")

    models = []
    for fold_idx in tqdm(range(1, 6), desc="Loading Models", unit="fold"):
        model_path = model_dir / f'fold{fold_idx}_best.pth'

        model = OptimizedGNN(
            num_esm2_layers=1,
            esm2_dim=node_dim,
            edge_dim=128,
            hidden_dim=256,
            num_gnn_layers=2,
            dropout=0.3,
            use_scalar_mix=False
        ).to(device)

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        models.append(model)

    print(f"✓ 成功加载 {len(models)} 个fold模型")

    # 路径配置
    boltz2_dir = Path('/data3/CHD_boltz2_embeddings')
    output_dir = Path('predictions')
    output_dir.mkdir(exist_ok=True)

    # 断点续传逻辑
    checkpoint_file = output_dir / f'chd_boltz2_single_seed{args.seed}_checkpoint.pkl'
    temp_predictions_file = output_dir / f'chd_boltz2_single_seed{args.seed}_temp_predictions.csv'

    start_idx = 0
    if checkpoint_file.exists() and temp_predictions_file.exists():
        print(f"发现断点续传文件，读取进度...")
        df_existing = pd.read_csv(temp_predictions_file)
        start_idx = len(df_existing)
        print(f"已跳过前 {start_idx} 个样本")

    # 扫描文件时增加提示
    print(f"正在扫描 /data3/CHD_boltz2_embeddings 目录，请稍候...", end="", flush=True)
    all_embeddings = list(boltz2_dir.glob('embeddings_*.npz'))
    print(f" 完成! 找到 {len(all_embeddings)} 个文件")

    # 读取训练样本信息
    train_df = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/CHD_binder_sensing_folds.csv')
    train_names = set(train_df['name'].tolist())
    train_lengths = dict(zip(train_df['name'],
                            train_df['sequence'].str.replace('*', '', regex=False).str.len()))

    print(f"训练样本数: {len(train_names)}")

    # 预测主循环
    print("\n开始预测任务...")

    predictions = []
    failed_samples = []

    # 使用 tqdm 包装主循环
    pbar = tqdm(total=len(all_embeddings), initial=start_idx, desc="Predicting", unit="seq", dynamic_ncols=True, smoothing=0.1)

    files_to_process = all_embeddings[start_idx:]

    for i_offset, emb_file in enumerate(files_to_process):
        current_idx = start_idx + i_offset

        # 保存中间结果
        if current_idx > 0 and current_idx % save_interval == 0:
            if predictions:
                df_temp = pd.DataFrame(predictions)
                df_temp.to_csv(temp_predictions_file, index=False)

                with open(checkpoint_file, 'wb') as f:
                    pickle.dump({'start_idx': current_idx, 'predictions': predictions, 'failed_samples': failed_samples}, f)

            pbar.set_postfix({'Saved': f"Idx {current_idx}", 'Fail': len(failed_samples)})

        # 核心预测逻辑
        name = emb_file.stem.replace('embeddings_', '')

        try:
            if name in train_lengths:
                binder_length = train_lengths[name]
            else:
                data = np.load(emb_file)
                total_len = data['s'].shape[1]
                binder_length = total_len - 47

            single_emb, pair_emb = load_boltz2_embeddings(emb_file, binder_length)
            edge_index, edge_features = construct_topk_graph(pair_emb, k=8)
            num_edges = edge_index.shape[1]

            mean_pred, std_pred, fold_preds = predict_single_sample(
                models, single_emb, edge_index, edge_features, num_edges, device
            )

            result = {
                'name': name,
                'predicted_sensing_fold': mean_pred,
                'prediction_std': std_pred,
                'fold1_pred': fold_preds[0],
                'fold2_pred': fold_preds[1],
                'fold3_pred': fold_preds[2],
                'fold4_pred': fold_preds[3],
                'fold5_pred': fold_preds[4],
                'is_training': name in train_names
            }

            predictions.append(result)

        except Exception as e:
            failed_samples.append((name, str(e)))
            if len(failed_samples) <= 10:
                tqdm.write(f"[WARN] {name}: {str(e)[:80]}")
            elif len(failed_samples) == 11:
                tqdm.write("... (后续错误不再打印)")

        pbar.update(1)

    pbar.close()

    # 最终保存
    print("\n" + "="*80)
    print("正在保存最终结果...")

    if predictions:
        df_temp = pd.DataFrame(predictions)
        df_temp.to_csv(temp_predictions_file, index=False)

    # 删除checkpoint文件
    if checkpoint_file.exists():
        os.remove(checkpoint_file)

    # 预测完成统计
    print(f"\n{'='*80}")
    print(f"预测完成统计")
    print(f"{'='*80}")
    print(f"✓ 成功预测: {len(predictions):,} 个样本")
    print(f"✗ 失败样本: {len(failed_samples)} 个")

    # 创建DataFrame并排序
    df_pred = pd.DataFrame(predictions)
    df_pred = df_pred.sort_values('predicted_sensing_fold', ascending=False).reset_index(drop=True)
    df_pred['rank'] = df_pred.index + 1
    df_pred['percentile'] = (df_pred['rank'] / len(df_pred) * 100).round(2)

    # 统计
    print("\n" + "="*80)
    print("预测统计")
    print("="*80)
    print(f"预测值范围: [{df_pred['predicted_sensing_fold'].min():.4f}, {df_pred['predicted_sensing_fold'].max():.4f}]")
    print(f"均值: {df_pred['predicted_sensing_fold'].mean():.4f}")
    print(f"标准差: {df_pred['predicted_sensing_fold'].std():.4f}")
    print(f"中位数: {df_pred['predicted_sensing_fold'].median():.4f}")

    # Top 10
    print("\n" + "="*80)
    print("Top 10 候选")
    print("="*80)
    for i, row in df_pred.head(10).iterrows():
        train_mark = "[TRAIN]" if row['is_training'] else ""
        print(f"{row['rank']:3d}. {row['name']:<45} → {row['predicted_sensing_fold']:8.4f} (±{row['prediction_std']:5.4f}) {train_mark}")

    # 训练样本排名分析
    if len(df_pred) > 0:
        print("\n" + "="*80)
        print("训练样本排名分析")
        print("="*80)

        training_samples = df_pred[df_pred['is_training']].copy()
        training_samples = training_samples.merge(
            train_df[['name', 'sensing folds']],
            on='name'
        )

        print(f"\n训练样本数: {len(training_samples)}")

        if len(training_samples) > 0:
            rho, pval = spearmanr(training_samples['sensing folds'], training_samples['predicted_sensing_fold'])
            print(f"预测 vs 真实 Spearman: {rho:.4f} (p={pval:.4e})")

            print(f"\n排名统计:")
            print(f"  平均排名: {training_samples['rank'].mean():.0f} / {len(df_pred)}")
            print(f"  平均百分位: {training_samples['percentile'].mean():.2f}%")
            print(f"  最佳排名: {training_samples['rank'].min()} ({training_samples['percentile'].min():.2f}%)")
            print(f"  最差排名: {training_samples['rank'].max()} ({training_samples['percentile'].max():.2f}%)")

    # 保存最终结果
    print("\n" + "="*80)
    print("保存最终结果")
    print("="*80)
    print(f"保存到目录: {output_dir.resolve()}")

    # 完整预测结果
    output_file = output_dir / f'chd_boltz2_single_seed{args.seed}_predictions.csv'
    print(f"保存完整预测 ({len(df_pred)} 行)...")
    df_pred.to_csv(output_file, index=False)
    print(f"✓ 完整预测: {output_file}")

    # 删除临时文件
    if temp_predictions_file.exists():
        os.remove(temp_predictions_file)
        print(f"✓ 已删除临时文件")

    # Top 1000
    top1000_file = output_dir / f'chd_boltz2_single_seed{args.seed}_top1000.csv'
    df_pred.head(1000).to_csv(top1000_file, index=False)
    print(f"✓ Top 1000: {top1000_file}")

    # 训练样本排名
    if len(training_samples) > 0:
        training_file = output_dir / f'chd_boltz2_single_seed{args.seed}_training_ranking.csv'
        training_samples.to_csv(training_file, index=False)
        print(f"✓ 训练样本排名: {training_file}")

    print("\n" + "="*80)
    print("预测完成！")
    print("="*80)


if __name__ == "__main__":
    main()
