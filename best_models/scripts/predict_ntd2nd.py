"""
使用模型预测NTD 2nd round的13个样本，对比MSE和DPO效果
"""

import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy.stats import spearmanr
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

from optimized_gnn_models import OptimizedGNN


def load_af3_embeddings(npz_file, binder_length):
    data = np.load(npz_file)
    single_emb = data['single_embeddings'][:binder_length, :]
    pair_emb = data['pair_embeddings'][:binder_length, :binder_length, :]
    return single_emb, pair_emb


def construct_topk_graph(pair_embeddings, k=8):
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


def predict_sample(models, node_features, edge_index, edge_features, num_edges, device):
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
    parser = argparse.ArgumentParser(description='预测NTD 2nd round')
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['mse', 'dpo'],
                       help='模型类型: mse=原始MSE, dpo=DPO')
    parser.add_argument('--variant', type=str, required=True,
                       choices=['af3_single_only', 'esm2_af3_combined'])
    parser.add_argument('--seed', type=int, required=True,
                       help='随机种子')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use_reset_mlp', action='store_true', default=False,
                       help='是否使用reset_mlp的DPO模型')

    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    BASE_DIR = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/best_models')

    # 配置
    variant_configs = {
        'af3_single_only': {'node_dim': 384, 'desc': 'AF3 single only'},
        'esm2_af3_combined': {'node_dim': 1664, 'desc': 'ESM2 + AF3'}
    }
    config = variant_configs[args.variant]
    node_dim = config['node_dim']

    # 模型路径
    if args.model_type == 'mse':
        model_dir = BASE_DIR / f'{args.variant}_with_receptor_seed{args.seed}'
        model_prefix = 'fold'
        model_suffix = '_best.pth'
    else:  # dpo
        if args.use_reset_mlp:
            model_dir = BASE_DIR / f'dpo_{args.variant}_seed{args.seed}_reset_mlp'
        else:
            model_dir = BASE_DIR / f'dpo_best_v1' / f'dpo_{args.variant}_seed{args.seed}'
        model_prefix = 'fold'
        model_suffix = '_dpo_best.pth'

    print("="*60)
    print(f"NTD 2nd Round 预测")
    print(f"模型类型: {args.model_type}, 变体: {args.variant}")
    print(f"种子: {args.seed}, Reset MLP: {args.use_reset_mlp}")
    print(f"模型目录: {model_dir}")
    print("="*60)

    # 加载5折模型
    models = []
    for fold_idx in range(1, 6):
        model_path = model_dir / f'{model_prefix}{fold_idx}{model_suffix}'
        if not model_path.exists():
            print(f"模型不存在: {model_path}")
            return

        model = OptimizedGNN(
            num_esm2_layers=1, esm2_dim=node_dim, edge_dim=128,
            hidden_dim=256, num_gnn_layers=2, dropout=0.3, use_scalar_mix=False
        ).to(device)

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        models.append(model)

    print(f"✓ 成功加载 {len(models)} 个模型")

    # 加载NTD 2nd数据
    df_ntd2 = pd.read_csv(BASE_DIR / 'NTD_2nd_round_sensing_folds_.csv')
    print(f"\nNTD 2nd round: {len(df_ntd2)} 样本")
    print(f"活性范围: {df_ntd2['sensing folds'].min():.3f} - {df_ntd2['sensing folds'].max():.3f}")

    # 路径配置
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/with_receptor')
    esm2_dir = BASE_DIR / 'Candidates_Prediction' / 'candidates_esm2_pt'

    # 预测
    print("\n开始预测...")
    results = []
    failed = []

    for idx, row in df_ntd2.iterrows():
        name = row['name']
        true_activity = row['sensing folds']

        try:
            # 加载AF3 embedding
            af3_file = af3_dir / f"{name}_seed-1_embeddings.npz"
            if not af3_file.exists():
                failed.append((name, "AF3文件不存在"))
                continue

            af3_single, af3_pair = load_af3_embeddings(af3_file, binder_length=999)  # 会自动截断

            binder_length = af3_single.shape[0]

            # 节点特征
            if args.variant == 'af3_single_only':
                node_features = af3_single
            else:  # combined
                # 加载ESM2
                parts = name.rsplit('_', 1)
                if len(parts) == 2:
                    esm2_filename = parts[0] + '_' + parts[1].upper() + '.pt'
                else:
                    esm2_filename = name.upper() + '.pt'
                esm2_file = esm2_dir / esm2_filename

                if not esm2_file.exists():
                    failed.append((name, f"ESM2文件不存在: {esm2_filename}"))
                    continue

                esm2_data = torch.load(esm2_file, map_location='cpu', weights_only=False)
                esm2_emb = esm2_data['representations'][32].numpy()

                # 长度对齐
                min_len = min(esm2_emb.shape[0], af3_single.shape[0])
                esm2_emb = esm2_emb[:min_len, :]
                af3_single_cut = af3_single[:min_len, :]
                af3_pair_cut = af3_pair[:min_len, :min_len, :]

                node_features = np.concatenate([esm2_emb, af3_single_cut], axis=1)
                af3_pair = af3_pair_cut
                binder_length = min_len

            # 构建图
            edge_index, edge_features = construct_topk_graph(af3_pair, k=8)
            num_edges = edge_index.shape[1]

            # 预测
            mean_pred, std_pred, fold_preds = predict_sample(
                models, node_features, edge_index, edge_features, num_edges, device
            )

            results.append({
                'name': name,
                'true_activity': true_activity,
                'predicted': mean_pred,
                'std': std_pred,
                'fold1': fold_preds[0],
                'fold2': fold_preds[1],
                'fold3': fold_preds[2],
                'fold4': fold_preds[3],
                'fold5': fold_preds[4]
            })

        except Exception as e:
            failed.append((name, str(e)[:100]))

    print(f"\n✓ 成功预测: {len(results)}, 失败: {len(failed)}")
    if failed:
        print("失败样本:")
        for name, err in failed:
            print(f"  {name}: {err}")

    if len(results) == 0:
        print("没有成功预测的样本")
        return

    # 创建结果DataFrame
    df_results = pd.DataFrame(results)

    # 计算Spearman
    rho, pvalue = spearmanr(df_results['true_activity'], df_results['predicted'])
    tau, _ = spearmanr(df_results['true_activity'], df_results['predicted'])  # scipy可能没有kendalltau

    print("\n" + "="*60)
    print("预测结果")
    print("="*60)

    print(f"\nSpearman相关系数: {rho:.4f} (p={pvalue:.4f})")
    print(f"预测均值: {df_results['predicted'].mean():.4f}, 标准差: {df_results['predicted'].std():.4f}")
    print(f"真实均值: {df_results['true_activity'].mean():.4f}, 标准差: {df_results['true_activity'].std():.4f}")

    print("\n详细结果:")
    df_results['rank'] = df_results['predicted'].rank(ascending=False).astype(int)
    df_results['true_rank'] = df_results['true_activity'].rank(ascending=False).astype(int)
    df_results['rank_diff'] = df_results['true_rank'] - df_results['rank']

    for _, row in df_results.iterrows():
        print(f"  {row['name']:<35} True: {row['true_activity']:.3f} ({row['true_rank']:2d}) | "
              f"Pred: {row['predicted']:.3f} ({row['rank']:2d}) | Diff: {row['rank_diff']:+d}")

    # 保存结果
    output_file = BASE_DIR / f'ntd2nd_{args.model_type}_{args.variant}_seed{args.seed}'
    if args.model_type == 'dpo' and args.use_reset_mlp:
        output_file = output_file / '_reset_mlp'
    output_file = str(output_file).replace('_reset_mlp_reset_mlp', '_reset_mlp') + '.csv'
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df_results.to_csv(output_file, index=False)
    print(f"\n✓ 结果保存到: {output_file}")

    return rho, df_results


if __name__ == "__main__":
    main()
