"""
使用 ESM2+Boltz2 combined seed456 的3个fold模型预测候选序列
预测 43,244 个候选样本 (取ESM2和Boltz2的交集)
支持断点续传和中间结果保存

命令行参数:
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
import os
import pickle
from tqdm import tqdm

warnings.filterwarnings('ignore')
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')
sys.stdout.flush()
sys.stderr.flush()

from optimized_gnn_models import OptimizedGNN


def load_esm2_embedding(npz_file):
    """加载ESM2 layer 32 embedding"""
    data = np.load(npz_file)
    return data['representations']  # (seq_len, 1280)


def load_boltz2_embeddings(npz_file, binder_length):
    """从Boltz2文件加载embeddings并提取binder部分"""
    data = np.load(npz_file)
    single_emb = data['s'][0, :binder_length, :]  # (seq_len, 384)
    pair_emb = data['z'][0, :binder_length, :binder_length, :]  # (seq_len, seq_len, 128)
    return single_emb, pair_emb


def construct_topk_graph(pair_embeddings, k=8):
    """构建Top-K=8稀疏图"""
    seq_len = pair_embeddings.shape[0]
    pair_norms = np.linalg.norm(pair_embeddings, axis=-1)

    edge_index_list = []
    edge_feature_list = []

    for i in range(seq_len):
        neighbors = []
        # 序列邻边 (±1, ±2)
        for offset in [-2, -1, 1, 2]:
            j = i + offset
            if 0 <= j < seq_len:
                neighbors.append(j)
                edge_index_list.append([i, j])
                edge_feature_list.append(pair_embeddings[i, j])

        # Top-K长程边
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
    """使用3个fold模型集成预测"""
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
    parser = argparse.ArgumentParser(description='预测CHD候选序列 - ESM2+Boltz2 combined seed456')
    parser.add_argument('--gpu', type=int, default=0, help='GPU编号')
    parser.add_argument('--save_interval', type=int, default=1000, help='每多少样本保存一次中间结果')

    args = parser.parse_args()

    seed = 456
    esm2_dim = 1280
    boltz2_dim = 384
    node_dim = esm2_dim + boltz2_dim  # 1664D
    save_interval = args.save_interval

    print("="*80, flush=True)
    print(f"CHD 候选序列预测 - ESM2+Boltz2 Combined (Seed {seed})", flush=True)
    print("="*80, flush=True)
    print(f"节点特征: ESM2 ({esm2_dim}D) + Boltz2 ({boltz2_dim}D) = {node_dim}D", flush=True)
    print(f"边特征: Boltz2 pair (128D)", flush=True)
    print(f"使用模型: 3-fold ensemble", flush=True)
    print(f"保存间隔: {save_interval} 样本", flush=True)
    print("="*80, flush=True)

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}')
    print(f"\n使用设备: {device}", flush=True)

    # 加载3个fold模型
    model_dir = Path(f'/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/results/chd_esm2_boltz2_combined_seed{seed}')
    print(f"\n加载模型...", flush=True)

    models = []
    for fold_idx in [1, 2, 3]:
        model_path = model_dir / f'fold{fold_idx}_best.pth'

        model = OptimizedGNN(
            num_esm2_layers=1,
            esm2_dim=node_dim,  # 1664D combined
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
        print(f"  ✓ Fold {fold_idx} loaded", flush=True)

    print(f"✓ 成功加载 {len(models)} 个fold模型", flush=True)

    # 路径配置
    esm2_dir = Path('/data3/CHD_candidates_esm2')
    boltz2_dir = Path('/data3/CHD_boltz2_embeddings')
    output_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/predictions')
    output_dir.mkdir(exist_ok=True)

    # 断点续传
    checkpoint_file = output_dir / f'checkpoint_combined_seed{seed}.pkl'
    temp_predictions_file = output_dir / f'temp_combined_seed{seed}.csv'

    start_idx = 0
    if checkpoint_file.exists() and temp_predictions_file.exists():
        print(f"\n发现断点续传文件，读取进度...", flush=True)
        df_existing = pd.read_csv(temp_predictions_file)
        start_idx = len(df_existing)
        print(f"已完成前 {start_idx} 个样本", flush=True)

    # 扫描文件 - 以ESM2为主（更全）
    print(f"\n正在扫描 {esm2_dir} 目录...", end="", flush=True)
    all_esm2_files = sorted(list(esm2_dir.glob('rank*.npz')))
    print(f" 完成! 找到 {len(all_esm2_files)} 个ESM2文件", flush=True)

    # 检查Boltz2文件
    print(f"正在扫描 {boltz2_dir} 目录...", end="", flush=True)
    boltz2_files = sorted(list(boltz2_dir.glob('embeddings_*.npz')))
    boltz2_names = set([f.stem.replace('embeddings_', '') for f in boltz2_files])
    print(f" 完成! 找到 {len(boltz2_files)} 个Boltz2文件", flush=True)

    # 读取训练样本信息
    train_df = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/CHD_binder_sensing_folds.csv')
    train_names = set(train_df['name'].tolist())
    train_lengths = dict(zip(train_df['name'],
                            train_df['sequence'].str.replace('*', '', regex=False).str.len()))

    print(f"训练样本数: {len(train_names)}", flush=True)

    # 预测主循环
    print("\n开始预测任务...", flush=True)

    predictions = []
    failed_samples = []
    skipped_no_boltz2 = []

    pbar = tqdm(total=len(all_esm2_files), initial=start_idx, desc="Predicting", unit="seq", dynamic_ncols=True)

    files_to_process = all_esm2_files[start_idx:]

    for i_offset, esm2_file in enumerate(files_to_process):
        current_idx = start_idx + i_offset

        # 保存中间结果
        if current_idx > 0 and current_idx % save_interval == 0:
            if predictions:
                df_temp = pd.DataFrame(predictions)
                df_temp.to_csv(temp_predictions_file, index=False)

                with open(checkpoint_file, 'wb') as f:
                    pickle.dump({
                        'start_idx': current_idx,
                        'predictions': predictions,
                        'failed_samples': failed_samples,
                        'skipped_no_boltz2': skipped_no_boltz2
                    }, f)

            pbar.set_postfix({
                'Saved': f"{current_idx}",
                'Fail': len(failed_samples),
                'Skip': len(skipped_no_boltz2)
            })

        name = esm2_file.stem  # 例如: rank00001_chd_binder_4006_1_ARG116

        # 检查是否有对应的Boltz2文件
        if name not in boltz2_names:
            skipped_no_boltz2.append(name)
            pbar.update(1)
            continue

        try:
            # 确定binder长度
            if name in train_lengths:
                binder_length = train_lengths[name]
            else:
                # 从Boltz2文件推断
                boltz2_file = boltz2_dir / f'embeddings_{name}.npz'
                data = np.load(boltz2_file)
                total_len = data['s'].shape[1]
                binder_length = total_len - 47  # CHD ligand长度

            # 加载ESM2 embedding
            esm2_emb = load_esm2_embedding(esm2_file)  # (seq_len, 1280)

            # 加载Boltz2 embeddings
            boltz2_file = boltz2_dir / f'embeddings_{name}.npz'
            boltz2_single, pair_emb = load_boltz2_embeddings(boltz2_file, binder_length)

            # 拼接节点特征
            if esm2_emb.shape[0] != boltz2_single.shape[0]:
                raise ValueError(f"ESM2 ({esm2_emb.shape[0]}) 和 Boltz2 ({boltz2_single.shape[0]}) 长度不匹配")

            combined_node = np.concatenate([esm2_emb, boltz2_single], axis=1)  # (seq_len, 1664)

            # 构建图
            edge_index, edge_features = construct_topk_graph(pair_emb, k=8)
            num_edges = edge_index.shape[1]

            # 预测
            mean_pred, std_pred, fold_preds = predict_single_sample(
                models, combined_node, edge_index, edge_features, num_edges, device
            )

            result = {
                'name': name,
                'predicted_sensing_fold': mean_pred,
                'prediction_std': std_pred,
                'fold1_pred': fold_preds[0],
                'fold2_pred': fold_preds[1],
                'fold3_pred': fold_preds[2],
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
    print("\n" + "="*80, flush=True)
    print("正在保存最终结果...", flush=True)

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
    if len(training_samples) > 0:
        training_samples = training_samples.merge(
            train_df[['name', 'sensing folds']], on='name'
        )

    # 保存完整预测
    output_file = output_dir / f'chd_combined_seed{seed}_all_predictions.csv'
    df_pred.to_csv(output_file, index=False)
    print(f"✓ 完整预测 ({len(df_pred)} 样本): {output_file}", flush=True)

    # 删除临时文件
    if temp_predictions_file.exists():
        os.remove(temp_predictions_file)
        print(f"✓ 已删除临时文件", flush=True)

    # Top 1000
    top1000_file = output_dir / f'chd_combined_seed{seed}_top1000.csv'
    df_pred.head(1000).to_csv(top1000_file, index=False)
    print(f"✓ Top 1000: {top1000_file}", flush=True)

    # 训练样本排名
    if len(training_samples) > 0:
        training_file = output_dir / f'chd_combined_seed{seed}_training_ranking.csv'
        training_samples.to_csv(training_file, index=False)
        print(f"✓ 训练样本排名: {training_file}", flush=True)

        # Spearman相关性
        rho, pval = spearmanr(training_samples['sensing folds'], training_samples['predicted_sensing_fold'])
        print(f"\n训练样本 Spearman ρ: {rho:.4f} (p={pval:.4e})", flush=True)

    # 失败样本
    if failed_samples:
        failed_file = output_dir / f'chd_combined_seed{seed}_failed_samples.txt'
        with open(failed_file, 'w') as f:
            for name, error in failed_samples:
                f.write(f"{name}\t{error}\n")
        print(f"✓ 失败样本 ({len(failed_samples)}): {failed_file}", flush=True)

    # 跳过样本（无Boltz2）
    if skipped_no_boltz2:
        skipped_file = output_dir / f'chd_combined_seed{seed}_skipped_no_boltz2.txt'
        with open(skipped_file, 'w') as f:
            for name in skipped_no_boltz2:
                f.write(f"{name}\n")
        print(f"✓ 跳过样本(无Boltz2) ({len(skipped_no_boltz2)}): {skipped_file}", flush=True)

    print("\n" + "="*80, flush=True)
    print(f"预测完成！成功 {len(predictions)} / 失败 {len(failed_samples)} / 跳过 {len(skipped_no_boltz2)}", flush=True)
    print("="*80, flush=True)


if __name__ == "__main__":
    main()
