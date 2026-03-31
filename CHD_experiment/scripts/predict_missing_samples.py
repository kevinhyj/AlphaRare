"""
预测缺失的训练样本
- Boltz2 single: rank00012, rank00022
- Combined: rank00565, rank00502, rank01250, rank01927 (处理长度不匹配问题)
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')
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
    device = torch.device('cuda:0')
    seed = 456

    # 读取训练数据获取长度信息
    train_df = pd.read_csv('../CHD_binder_sensing_folds.csv')
    train_lengths = dict(zip(train_df['name'],
                            train_df['sequence'].str.replace('*', '', regex=False).str.len()))

    boltz2_dir = Path('/data3/CHD_boltz2_embeddings')
    esm2_dir = Path('/data3/CHD_candidates_esm2')

    # 缺失样本
    missing_boltz2 = ['rank00012_chd_binder_8016_0_GLU115', 'rank00022_chd_binder_3904_1_LEU36']
    missing_combined = ['rank00565_chd_binder_2192_0_THR68', 'rank00502_chd_binder_7326_0_SER64',
                       'rank01250_chd_binder_8661_0_THR90', 'rank01927_chd_binder_8347_0_THR118']

    results = {
        'boltz2': [],
        'combined': []
    }

    # ============ Boltz2 Single 预测 ============
    print("="*80)
    print("预测 Boltz2 Single 缺失样本")
    print("="*80)

    # 加载Boltz2 single模型
    model_dir = Path(f'../results/chd_boltz2_single_seed{seed}')
    boltz2_models = []
    for fold_idx in [1, 2, 3]:
        model = OptimizedGNN(
            num_esm2_layers=1,
            esm2_dim=384,
            edge_dim=128,
            hidden_dim=256,
            num_gnn_layers=2,
            dropout=0.3,
            use_scalar_mix=False
        ).to(device)

        checkpoint = torch.load(model_dir / f'fold{fold_idx}_best.pth', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        boltz2_models.append(model)

    print(f"✓ 加载了 {len(boltz2_models)} 个Boltz2 single模型\n")

    for name in missing_boltz2:
        print(f"预测: {name}")
        try:
            # 获取长度
            if name in train_lengths:
                binder_length = train_lengths[name]
            else:
                data = np.load(boltz2_dir / f'embeddings_{name}.npz')
                binder_length = data['s'].shape[1] - 47

            # 加载Boltz2
            boltz2_file = boltz2_dir / f'embeddings_{name}.npz'
            single_emb, pair_emb = load_boltz2_embeddings(boltz2_file, binder_length)

            # 构建图
            edge_index, edge_features = construct_topk_graph(pair_emb, k=8)
            num_edges = edge_index.shape[1]

            # 预测
            mean_pred, std_pred, fold_preds = predict_single_sample(
                boltz2_models, single_emb, edge_index, edge_features, num_edges, device
            )

            results['boltz2'].append({
                'name': name,
                'predicted_sensing_fold': mean_pred,
                'prediction_std': std_pred,
                'fold1_pred': fold_preds[0],
                'fold2_pred': fold_preds[1],
                'fold3_pred': fold_preds[2]
            })

            print(f"  ✓ 预测值: {mean_pred:.4f} ± {std_pred:.4f}")

        except Exception as e:
            print(f"  ✗ 失败: {e}")

    # ============ Combined 预测 ============
    print("\n" + "="*80)
    print("预测 ESM2+Boltz2 Combined 缺失样本")
    print("="*80)

    # 加载Combined模型
    model_dir = Path(f'../results/chd_esm2_boltz2_combined_seed{seed}')
    combined_models = []
    for fold_idx in [1, 2, 3]:
        model = OptimizedGNN(
            num_esm2_layers=1,
            esm2_dim=1664,  # 1280 + 384
            edge_dim=128,
            hidden_dim=256,
            num_gnn_layers=2,
            dropout=0.3,
            use_scalar_mix=False
        ).to(device)

        checkpoint = torch.load(model_dir / f'fold{fold_idx}_best.pth', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        combined_models.append(model)

    print(f"✓ 加载了 {len(combined_models)} 个Combined模型\n")

    for name in missing_combined:
        print(f"预测: {name}")
        try:
            # 加载ESM2
            esm2_file = esm2_dir / f'{name}.npz'
            esm2_emb = load_esm2_embedding(esm2_file)

            # 加载Boltz2
            if name in train_lengths:
                binder_length = train_lengths[name]
            else:
                data = np.load(boltz2_dir / f'embeddings_{name}.npz')
                binder_length = data['s'].shape[1] - 47

            boltz2_file = boltz2_dir / f'embeddings_{name}.npz'
            boltz2_single, pair_emb = load_boltz2_embeddings(boltz2_file, binder_length)

            print(f"  ESM2 shape: {esm2_emb.shape}, Boltz2 shape: {boltz2_single.shape}")

            # 处理长度不匹配：截取到较短长度
            min_len = min(esm2_emb.shape[0], boltz2_single.shape[0])
            if esm2_emb.shape[0] != boltz2_single.shape[0]:
                print(f"  ⚠ 长度不匹配，截取到 {min_len}")
                esm2_emb = esm2_emb[:min_len]
                boltz2_single = boltz2_single[:min_len]
                pair_emb = pair_emb[:min_len, :min_len]

            # 拼接节点特征
            combined_node = np.concatenate([esm2_emb, boltz2_single], axis=1)

            # 构建图
            edge_index, edge_features = construct_topk_graph(pair_emb, k=8)
            num_edges = edge_index.shape[1]

            # 预测
            mean_pred, std_pred, fold_preds = predict_single_sample(
                combined_models, combined_node, edge_index, edge_features, num_edges, device
            )

            results['combined'].append({
                'name': name,
                'predicted_sensing_fold': mean_pred,
                'prediction_std': std_pred,
                'fold1_pred': fold_preds[0],
                'fold2_pred': fold_preds[1],
                'fold3_pred': fold_preds[2]
            })

            print(f"  ✓ 预测值: {mean_pred:.4f} ± {std_pred:.4f}")

        except Exception as e:
            print(f"  ✗ 失败: {e}")

    # 保存结果
    print("\n" + "="*80)
    print("保存补充预测结果")
    print("="*80)

    if results['boltz2']:
        df_b = pd.DataFrame(results['boltz2'])
        output_b = Path('../predictions/missing_boltz2_single_seed456.csv')
        df_b.to_csv(output_b, index=False)
        print(f"✓ Boltz2 single: {output_b}")

    if results['combined']:
        df_c = pd.DataFrame(results['combined'])
        output_c = Path('../predictions/missing_combined_seed456.csv')
        df_c.to_csv(output_c, index=False)
        print(f"✓ Combined: {output_c}")

    print("\n预测完成!")


if __name__ == "__main__":
    main()
