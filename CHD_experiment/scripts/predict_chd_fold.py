"""
使用 CHD 部分fold模型预测候选序列
支持边预测边写入，中间结果保存，断点续传
默认使用 fold 4 和 fold 5

命令行参数:
    --seed: 随机种子
    --gpu: GPU编号
    --folds: 使用的fold列表 (默认 4,5)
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

# 禁用输出缓存，立即显示
warnings.filterwarnings('ignore')
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')
sys.stdout.flush()
sys.stderr.flush()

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
    """使用指定模型集成预测"""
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
    parser = argparse.ArgumentParser(description='预测CHD候选序列 (指定fold)')
    parser.add_argument('--seed', type=int, default=2026, help='随机种子')
    parser.add_argument('--gpu', type=int, default=0, help='GPU编号')
    parser.add_argument('--folds', type=str, default='4,5', help='使用的fold列表 (逗号分隔)')
    parser.add_argument('--save_interval', type=int, default=1000, help='每多少样本保存一次中间结果')

    args = parser.parse_args()

    # 解析fold列表
    fold_list = [int(f) for f in args.folds.split(',')]
    node_dim = 384
    save_interval = args.save_interval
    folds_str = args.folds.replace(',', '')

    print("="*80, flush=True), flush=True
    print(f"CHD 候选序列预测 (Fold {args.folds})", flush=True), flush=True
    print("="*80, flush=True), flush=True
    print(f"节点特征: Boltz2 single ({node_dim}D)", flush=True), flush=True
    print(f"种子: {args.seed}", flush=True), flush=True
    print(f"使用的Fold: {fold_list}", flush=True), flush=True
    print(f"保存间隔: {save_interval} 样本", flush=True), flush=True
    print("="*80, flush=True), flush=True

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}')
    print(f"\n使用设备: {device}", flush=True), flush=True

    # 加载指定fold的模型
    model_dir = Path(f'/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/results/chd_boltz2_single_seed{args.seed}')
    print(f"\n加载模型 (Fold {args.folds})..."), flush=True

    models = []
    for fold_idx in tqdm(fold_list, desc="Loading Models", unit="fold"):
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

    print(f"✓ 成功加载 {len(models)} 个fold模型"), flush=True

    # 路径配置
    boltz2_dir = Path('/data3/CHD_boltz2_embeddings')
    output_dir = Path(f'predictions_fold{folds_str}')
    output_dir.mkdir(exist_ok=True)

    # 断点续传逻辑
    checkpoint_file = output_dir / f'checkpoint_seed{args.seed}.pkl'
    temp_predictions_file = output_dir / f'temp_predictions.csv'

    start_idx = 0
    if checkpoint_file.exists() and temp_predictions_file.exists():
        print(f"\n发现断点续传文件，读取进度..."), flush=True
        df_existing = pd.read_csv(temp_predictions_file)
        start_idx = len(df_existing)
        print(f"已跳过前 {start_idx} 个样本"), flush=True

    # 扫描文件
    print(f"正在扫描 /data3/CHD_boltz2_embeddings 目录...", end="", flush=True), flush=True
    all_embeddings = list(boltz2_dir.glob('embeddings_*.npz'))
    print(f" 完成! 找到 {len(all_embeddings)} 个文件"), flush=True

    # 读取训练样本信息
    train_df = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/CHD_binder_sensing_folds.csv')
    train_names = set(train_df['name'].tolist())
    train_lengths = dict(zip(train_df['name'],
                            train_df['sequence'].str.replace('*', '', regex=False).str.len()))

    print(f"训练样本数: {len(train_names)}"), flush=True

    # 预测主循环
    print("\n开始预测任务..."), flush=True

    predictions = []
    failed_samples = []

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
    print("\n" + "="*80), flush=True
    print("正在保存最终结果..."), flush=True

    if predictions:
        df_temp = pd.DataFrame(predictions)
        df_temp.to_csv(temp_predictions_file, index=False)

    # 删除checkpoint文件
    if checkpoint_file.exists():
        os.remove(checkpoint_file)

    # 创建DataFrame并排序
    df_pred = pd.DataFrame(predictions)
    df_pred = df_pred.sort_values('predicted_sensing_fold', ascending=False).reset_index(drop=True)
    df_pred['rank'] = df_pred.index + 1
    df_pred['percentile'] = (df_pred['rank'] / len(df_pred) * 100).round(2)

    # 训练样本分析
    training_samples = df_pred[df_pred['is_training']].copy()
    training_samples = training_samples.merge(
        train_df[['name', 'sensing folds']], on='name'
    )

    # 保存完整预测
    output_file = output_dir / f'chd_boltz2_single_seed{args.seed}_fold{folds_str}_predictions.csv'
    df_pred.to_csv(output_file, index=False)
    print(f"✓ 完整预测: {output_file}"), flush=True

    # 删除临时文件
    if temp_predictions_file.exists():
        os.remove(temp_predictions_file)
        print(f"✓ 已删除临时文件"), flush=True

    # Top 1000
    top1000_file = output_dir / f'chd_boltz2_single_seed{args.seed}_fold{folds_str}_top1000.csv'
    df_pred.head(1000).to_csv(top1000_file, index=False)
    print(f"✓ Top 1000: {top1000_file}"), flush=True

    # 训练样本排名
    if len(training_samples) > 0:
        training_file = output_dir / f'chd_boltz2_single_seed{args.seed}_fold{folds_str}_training_ranking.csv'
        training_samples.to_csv(training_file, index=False)
        print(f"✓ 训练样本排名: {training_file}"), flush=True

    # 高活性分析
    print("\n" + "="*80), flush=True
    print("高活性样本筛选分析 (Fold 4+5)"), flush=True
    print("="*80), flush=True

    training_samples_sorted = training_samples.sort_values('sensing folds', ascending=False).reset_index(drop=True)

    print("\n真实活性 Top 5:"), flush=True
    for i, row in training_samples_sorted.head(5).iterrows():
        status = '✓' if row['percentile'] < 30 else ('△' if row['percentile'] < 60 else '✗')
        print(f"  {status} {row['name'][:35]} 真实={row['sensing folds']:.2f} 预测百分位={row['percentile']:.1f}%"), flush=True

    if len(training_samples) > 0:
        rho, pval = spearmanr(training_samples['sensing folds'], training_samples['predicted_sensing_fold'])
        print(f"\n训练样本 Spearman: {rho:.4f} (p={pval:.4e})"), flush=True

    print("\n" + "="*80), flush=True
    print("预测完成！"), flush=True
    print("="*80), flush=True


if __name__ == "__main__":
    main()
