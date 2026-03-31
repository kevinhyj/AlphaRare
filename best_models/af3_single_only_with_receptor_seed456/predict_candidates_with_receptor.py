"""
使用 with_receptor 5折集成模型预测候选序列

支持两种节点特征配置:
1. af3_single_only (384D) - 最佳性能
2. esm2_af3_combined (1664D) - 最稳定

命令行参数:
    --variant: 节点特征变体 (af3_single_only | esm2_af3_combined)
    --seed: 随机种子 (推荐: af3用456, combined用42)
    --gpu: GPU编号
"""

import argparse
import numpy as np
import pandas as pd
import pickle
import torch
from pathlib import Path
from tqdm import tqdm
from scipy.stats import spearmanr
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

from optimized_gnn_models import OptimizedGNN


def load_esm2_embedding(pt_file, layer=32):
    """从.pt文件加载ESM2 layer 32 embedding"""
    data = torch.load(pt_file, map_location='cpu', weights_only=False)
    return data['representations'][layer].numpy()


def load_af3_embeddings(npz_file, binder_length):
    """从with_receptor文件加载AF3 embeddings并提取binder部分"""
    data = np.load(npz_file)
    single_emb = data['single_embeddings'][:binder_length, :]
    pair_emb = data['pair_embeddings'][:binder_length, :binder_length, :]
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
    parser = argparse.ArgumentParser(description='预测候选序列 (with_receptor)')
    parser.add_argument('--variant', type=str, required=True,
                       choices=['af3_single_only', 'esm2_af3_combined'],
                       help='节点特征变体')
    parser.add_argument('--seed', type=int, required=True,
                       help='随机种子 (推荐: af3用456, combined用42)')
    parser.add_argument('--gpu', type=int, required=True,
                       help='GPU编号')

    args = parser.parse_args()

    # 配置
    variant_configs = {
        'af3_single_only': {'node_dim': 384, 'desc': 'AF3 single only'},
        'esm2_af3_combined': {'node_dim': 1664, 'desc': 'ESM2 + AF3 single'}
    }

    config = variant_configs[args.variant]
    node_dim = config['node_dim']

    print("="*80)
    print(f"候选序列预测 (with_receptor)")
    print("="*80)
    print(f"变体: {args.variant} ({config['desc']})")
    print(f"节点维度: {node_dim}")
    print(f"种子: {args.seed}")
    print(f"GPU: {args.gpu}")
    print("="*80)

    # 设置设备
    device = torch.device(f'cuda:{args.gpu}')
    print(f"\n使用设备: {device} - {torch.cuda.get_device_name(args.gpu)}")

    # 加载5折模型
    model_dir = Path(f'results/with_receptor_{args.variant}_seed{args.seed}')
    print(f"\n加载5折模型: {model_dir}")

    models = []
    for fold_idx in range(1, 6):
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
    candidates_dir = Path('../Candidates_Prediction')
    esm2_dir = candidates_dir / 'candidates_esm2_pt'
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/with_receptor')

    # 读取候选列表
    df_candidates = pd.read_csv(candidates_dir / 'candidates_10874_af3_embeddings.csv')
    print(f"\n候选序列数量: {len(df_candidates)}")

    # 读取序列长度信息
    seq_df = pd.read_csv('../NTD_sequences.csv')
    seq_lengths = dict(zip(seq_df['Name'], seq_df['sequence'].str.len()))

    # 预测
    print("\n开始预测...")
    predictions = []
    failed_samples = []

    for idx, row in tqdm(df_candidates.iterrows(), total=len(df_candidates), desc="预测进度"):
        name = row['Unnamed: 0']

        try:
            # 获取序列长度
            if name in seq_lengths:
                binder_length = seq_lengths[name]
            else:
                # 如果不在训练集中，从AF3文件推断长度
                af3_file = af3_dir / f"{name}_seed-1_embeddings.npz"
                af3_data = np.load(af3_file)
                # with_receptor总长度通常是237，需要根据ESM2推断binder长度
                parts = name.rsplit('_', 1)
                if len(parts) == 2:
                    esm2_filename = parts[0] + '_' + parts[1].upper() + '.pt'
                else:
                    esm2_filename = name.upper() + '.pt'
                esm2_file = esm2_dir / esm2_filename
                esm2_data = torch.load(esm2_file, map_location='cpu', weights_only=False)
                binder_length = esm2_data['representations'][32].shape[0]

            # 加载ESM2 embedding
            parts = name.rsplit('_', 1)
            if len(parts) == 2:
                esm2_filename = parts[0] + '_' + parts[1].upper() + '.pt'
            else:
                esm2_filename = name.upper() + '.pt'
            esm2_file = esm2_dir / esm2_filename
            esm2_emb = load_esm2_embedding(esm2_file, layer=32)

            # 加载AF3 embeddings from with_receptor
            af3_file = af3_dir / f"{name}_seed-1_embeddings.npz"
            af3_single, af3_pair = load_af3_embeddings(af3_file, binder_length)

            # 长度对齐
            esm2_len = esm2_emb.shape[0]
            af3_len = af3_single.shape[0]

            if esm2_len != af3_len:
                min_len = min(esm2_len, af3_len)
                esm2_emb = esm2_emb[:min_len, :]
                af3_single = af3_single[:min_len, :]
                af3_pair = af3_pair[:min_len, :min_len, :]

            # 根据变体选择节点特征
            if args.variant == 'af3_single_only':
                node_features = af3_single
            elif args.variant == 'esm2_af3_combined':
                node_features = np.concatenate([esm2_emb, af3_single], axis=1)

            # 构建图
            edge_index, edge_features = construct_topk_graph(af3_pair, k=8)
            num_edges = edge_index.shape[1]

            # 预测
            mean_pred, std_pred, fold_preds = predict_single_sample(
                models, node_features, edge_index, edge_features, num_edges, device
            )

            result = {
                'name': name,
                'predicted_sensing_fold': mean_pred,
                'prediction_std': std_pred,
                'fold1_pred': fold_preds[0],
                'fold2_pred': fold_preds[1],
                'fold3_pred': fold_preds[2],
                'fold4_pred': fold_preds[3],
                'fold5_pred': fold_preds[4]
            }

            predictions.append(result)

        except Exception as e:
            failed_samples.append((name, str(e)))
            continue

    print(f"\n✓ 成功预测 {len(predictions)} 个候选序列")
    if failed_samples:
        print(f"✗ 失败样本 ({len(failed_samples)})")
        for name, error in failed_samples[:5]:
            print(f"  {name}: {error}")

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
    print(f"预测范围: {df_pred['predicted_sensing_fold'].max() - df_pred['predicted_sensing_fold'].min():.4f}")
    print(f"均值: {df_pred['predicted_sensing_fold'].mean():.4f}")
    print(f"标准差: {df_pred['predicted_sensing_fold'].std():.4f}")
    print(f"中位数: {df_pred['predicted_sensing_fold'].median():.4f}")

    print(f"\n不确定性统计 (5-fold标准差):")
    print(f"范围: [{df_pred['prediction_std'].min():.4f}, {df_pred['prediction_std'].max():.4f}]")
    print(f"均值: {df_pred['prediction_std'].mean():.4f}")

    # Top 10
    print("\n" + "="*80)
    print("Top 10 候选")
    print("="*80)
    for i, row in df_pred.head(10).iterrows():
        print(f"{row['rank']:3d}. {row['name']:<40} → {row['predicted_sensing_fold']:8.4f} (±{row['prediction_std']:5.4f})")

    # 分析训练样本排名
    print("\n" + "="*80)
    print("训练样本排名分析")
    print("="*80)

    activity_df = pd.read_csv('../NTD_activity.csv')
    training_samples = df_pred[df_pred['name'].isin(activity_df['Name'])].copy()
    training_samples = training_samples.merge(
        activity_df[['Name', 'sensing_fold']],
        left_on='name',
        right_on='Name'
    )

    print(f"\n在候选中找到 {len(training_samples)} 个训练样本")

    if len(training_samples) > 0:
        # Spearman相关性
        rho, pval = spearmanr(training_samples['sensing_fold'], training_samples['predicted_sensing_fold'])
        print(f"预测 vs 真实 Spearman: {rho:.4f} (p={pval:.4e})")

        # 排名统计
        print(f"\n排名统计:")
        print(f"  平均排名: {training_samples['rank'].mean():.0f} / {len(df_pred)}")
        print(f"  平均百分位: {training_samples['percentile'].mean():.2f}%")
        print(f"  最佳排名: {training_samples['rank'].min()} ({training_samples['percentile'].min():.2f}%)")
        print(f"  最差排名: {training_samples['rank'].max()} ({training_samples['percentile'].max():.2f}%)")

    # 保存结果
    print("\n" + "="*80)
    print("保存结果")
    print("="*80)

    output_dir = Path('../Candidates_Prediction')

    # 完整预测结果
    output_file = output_dir / f'with_receptor_{args.variant}_seed{args.seed}_predictions.csv'
    df_pred.to_csv(output_file, index=False)
    print(f"✓ 完整预测: {output_file}")

    # Top 1000
    top1000_file = output_dir / f'with_receptor_{args.variant}_seed{args.seed}_top1000.csv'
    df_pred.head(1000).to_csv(top1000_file, index=False)
    print(f"✓ Top 1000: {top1000_file}")

    # 训练样本排名
    if len(training_samples) > 0:
        training_file = output_dir / f'with_receptor_{args.variant}_seed{args.seed}_training_ranking.csv'
        training_samples.to_csv(training_file, index=False)
        print(f"✓ 训练样本排名: {training_file}")

    print("\n" + "="*80)
    print("预测完成！")
    print("="*80)


if __name__ == "__main__":
    main()
