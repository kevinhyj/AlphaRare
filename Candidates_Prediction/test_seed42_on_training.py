"""
使用seed 42训练的模型对36个训练样本进行预测
检查预测值分布是否改善
"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from optimized_gnn_models import OptimizedGNN
from scipy.stats import spearmanr

def load_esm2_embedding(pt_file, layer=32):
    data = torch.load(pt_file, map_location='cpu')
    return data['representations'][layer].numpy()

def load_af3_pair_embedding(npz_file, binder_length):
    data = np.load(npz_file)
    pair_embeddings = data['pair_embeddings']
    binder_pair = pair_embeddings[:binder_length, :binder_length, :]
    return binder_pair

def construct_topk_graph(pair_embeddings, k=8):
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
    edge_features = construct_topk_graph(af3_pair_emb, k=k)
    node_features = torch.FloatTensor(esm2_emb).unsqueeze(0).to(device)
    edge_features_tensor = torch.FloatTensor(edge_features).unsqueeze(0).to(device)

    seq_len = esm2_emb.shape[0]
    edge_index_list = []
    for i in range(seq_len):
        for j in range(seq_len):
            if np.linalg.norm(edge_features[i, j]) > 0:
                edge_index_list.append([i, j])

    if len(edge_index_list) == 0:
        edge_index_list = [[0, 0]]

    edge_index = torch.LongTensor(edge_index_list).T.unsqueeze(0).to(device)
    num_edges = torch.LongTensor([len(edge_index_list)]).to(device)

    with torch.no_grad():
        pred = model(node_features, edge_index, edge_features_tensor, num_edges)

    return pred.cpu().item()

def main():
    print("="*70)
    print("使用Seed 42模型对36个训练样本进行预测")
    print("="*70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}\n")

    # 加载模型
    model_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/seed42_single_layer_topk8')
    print("加载5个fold模型...")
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
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
        model = model.to(device)
        model.eval()
        models.append(model)
        print(f"  ✓ Fold {fold_idx}")

    # 读取训练样本的真实活性值
    graph_info = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/graph_info.csv')

    # 路径配置
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/esm2_embeddings')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/dimer')

    print(f"\n预测36个训练样本...\n")

    results = []
    for idx, row in graph_info.iterrows():
        protein_id = row['name']
        true_value = row['label']

        try:
            # 加载ESM2和AF3
            esm2_file = esm2_dir / f"{protein_id}.pt"
            af3_file = af3_dir / f"{protein_id.lower()}_dimer_seed-1_embeddings.npz"

            if not esm2_file.exists():
                print(f"  ESM2文件不存在: {esm2_file.name}")
                continue
            if not af3_file.exists():
                print(f"  AF3文件不存在: {af3_file.name}")
                continue

            esm2_emb = load_esm2_embedding(esm2_file, layer=32)
            binder_length = esm2_emb.shape[0]
            af3_pair_emb = load_af3_pair_embedding(af3_file, binder_length)

            # 5个模型集成预测
            preds = []
            for model in models:
                pred = predict_with_single_model(model, esm2_emb, af3_pair_emb, k=8, device=device)
                preds.append(pred)

            pred_mean = np.mean(preds)
            pred_std = np.std(preds)

            results.append({
                'ProteinID': protein_id,
                'True_Value': true_value,
                'Predicted_Value': pred_mean,
                'Prediction_Std': pred_std
            })

        except Exception as e:
            print(f"Error for {protein_id}: {e}")
            continue

    # 结果分析
    df_results = pd.DataFrame(results)

    print("="*70)
    print("预测完成!")
    print("="*70)
    print(f"\n成功预测: {len(df_results)} 个样本")

    if len(df_results) == 0:
        print("\n错误: 没有成功预测任何样本!")
        return

    df_results = df_results.sort_values('True_Value', ascending=False)

    print(f"\n真实值分布:")
    print(f"  范围: {df_results['True_Value'].min():.4f} - {df_results['True_Value'].max():.4f}")
    print(f"  平均值: {df_results['True_Value'].mean():.4f}")
    print(f"  标准差: {df_results['True_Value'].std():.4f}")

    print(f"\n预测值分布:")
    print(f"  范围: {df_results['Predicted_Value'].min():.4f} - {df_results['Predicted_Value'].max():.4f}")
    print(f"  平均值: {df_results['Predicted_Value'].mean():.4f}")
    print(f"  标准差: {df_results['Predicted_Value'].std():.4f}")

    # 计算相关性
    rho, p_value = spearmanr(df_results['True_Value'], df_results['Predicted_Value'])
    print(f"\nSpearman相关系数: {rho:.4f} (p={p_value:.4e})")

    print(f"\n详细结果 (按真实值降序):")
    print(df_results.to_string(index=False))

    # 保存结果
    output_file = Path('seed42_training_predictions.csv')
    df_results.to_csv(output_file, index=False)
    print(f"\n结果已保存至: {output_file}")

if __name__ == '__main__':
    main()
