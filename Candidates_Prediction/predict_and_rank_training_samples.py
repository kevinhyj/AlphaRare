"""
使用seed 42的5个fold模型对10,874个候选序列进行集成预测
分析36个训练样本在预测结果中的排名和分位数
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
    """构建Top-K稀疏图"""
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

def load_models(model_dir, device):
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
        model.load_state_dict(checkpoint)
        model = model.to(device)
        model.eval()

        models.append(model)

    return models

def predict_with_single_model(model, esm2_emb, af3_pair_emb, k=8, device='cuda'):
    """使用单个模型预测"""
    edge_features_full = construct_topk_graph(af3_pair_emb, k=k)

    node_features = torch.FloatTensor(esm2_emb).unsqueeze(0).to(device)

    # 构造edge_index和edge_features
    seq_len = esm2_emb.shape[0]
    edge_index_list = []
    edge_feature_list = []

    for i in range(seq_len):
        for j in range(seq_len):
            if np.linalg.norm(edge_features_full[i, j]) > 0:
                edge_index_list.append([i, j])
                edge_feature_list.append(edge_features_full[i, j])

    if len(edge_index_list) == 0:
        edge_index_list = [[0, 0]]
        edge_feature_list = [np.zeros(128)]

    edge_index = torch.LongTensor(edge_index_list).T.unsqueeze(0).to(device)
    edge_features = torch.FloatTensor(np.array(edge_feature_list)).unsqueeze(0).to(device)
    num_edges_tensor = torch.LongTensor([len(edge_index_list)]).to(device)

    with torch.no_grad():
        pred = model(node_features, edge_index, edge_features, num_edges_tensor)

    return pred.cpu().item()

def predict_with_ensemble(models, esm2_emb, af3_pair_emb, k=8, device='cuda'):
    """使用5个模型进行集成预测"""
    predictions = []

    for model in models:
        pred = predict_with_single_model(model, esm2_emb, af3_pair_emb, k, device)
        predictions.append(pred)

    return np.mean(predictions)

def main():
    print("="*80)
    print("使用Seed 42模型对10,874个候选序列进行集成预测")
    print("="*80)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}\n")

    # 路径配置
    esm2_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_esm2_pt')
    af3_dir = Path('/data4/huangyanjie/NCAA/af3_embedding_data/binder_NTD_embeddings/monomer')
    model_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/seed42_single_layer_topk8')
    sequences_csv = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')

    # 加载训练数据(36个样本)
    print("加载训练数据...")
    train_data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl')
    with open(train_data_file, 'rb') as f:
        train_data = pickle.load(f)

    print(f"训练样本数: {len(train_data)}")

    # 提取训练样本的名称和真实活性值
    train_names = [item['name'] for item in train_data]
    train_labels = [item['label'] for item in train_data]

    # 加载候选序列信息
    print("\n加载候选序列信息...")
    df = pd.read_csv(sequences_csv)
    print(f"候选样本数: {len(df)}")

    # 加载模型
    print("\n加载5个fold模型...")
    models = load_models(model_dir, device)
    print("模型加载完成!\n")

    # 对所有候选序列进行预测
    print("开始预测...")
    predictions = []
    names = []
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
            # AF3文件命名格式: {name}_monomer_seed-1_embeddings.npz (小写)
            af3_file_name = f"{name.lower()}_monomer_seed-1_embeddings.npz"
            af3_file = af3_dir / af3_file_name
            if not af3_file.exists():
                failed_count += 1
                continue

            af3_pair_emb = load_af3_pair_embedding(af3_file, binder_length)

            # 集成预测
            pred = predict_with_ensemble(models, esm2_emb, af3_pair_emb, k=8, device=device)

            predictions.append(pred)
            names.append(name)

        except Exception as e:
            if failed_count < 5:  # 只打印前5个错误
                print(f"\n错误样本: {name if 'name' in locals() else 'unknown'}")
                print(f"错误信息: {e}")
            failed_count += 1
            continue

    predictions = np.array(predictions)

    print(f"\n预测完成!")
    print(f"成功预测: {len(predictions)} 个样本")
    print(f"失败: {failed_count} 个样本")
    print(f"预测值范围: [{predictions.min():.4f}, {predictions.max():.4f}]")
    print(f"预测值均值: {predictions.mean():.4f}")
    print(f"预测值标准差: {predictions.std():.4f}")

    # 按预测值从大到小排序
    sorted_indices = np.argsort(predictions)[::-1]  # 降序
    sorted_predictions = predictions[sorted_indices]
    sorted_names = [names[i] for i in sorted_indices]

    # 找到36个训练样本在排序中的位置
    print("\n分析训练样本在候选集中的排名...")

    results = []
    for train_name, train_label in zip(train_names, train_labels):
        if train_name in sorted_names:
            rank = sorted_names.index(train_name) + 1  # 1-based rank
            percentile = (rank / len(sorted_names)) * 100
            pred_value = predictions[names.index(train_name)]

            results.append({
                'name': train_name,
                'true_activity': train_label,
                'predicted_value': pred_value,
                'rank': rank,
                'percentile': percentile
            })

    # 按真实活性值从大到小排序
    results.sort(key=lambda x: x['true_activity'], reverse=True)

    # 输出到文件
    output_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/training_samples_ranking_in_candidates.txt')

    with open(output_file, 'w') as f:
        f.write("="*100 + "\n")
        f.write("训练样本在10,874个候选序列中的排名分析\n")
        f.write("使用Seed 42的5-fold集成模型预测\n")
        f.write("="*100 + "\n\n")

        f.write(f"总候选序列数: {len(predictions)}\n")
        f.write(f"预测值范围: [{predictions.min():.4f}, {predictions.max():.4f}]\n")
        f.write(f"预测值均值: {predictions.mean():.4f} ± {predictions.std():.4f}\n\n")

        f.write("="*100 + "\n")
        f.write("训练样本排名 (按真实活性值从大到小排序)\n")
        f.write("="*100 + "\n\n")

        f.write(f"{'序号':<6} {'蛋白名称':<30} {'真实活性':<12} {'预测值':<12} {'排名':<8} {'分位数%':<10}\n")
        f.write("-"*100 + "\n")

        for i, result in enumerate(results, 1):
            f.write(f"{i:<6} {result['name']:<30} {result['true_activity']:<12.4f} "
                   f"{result['predicted_value']:<12.4f} {result['rank']:<8} {result['percentile']:<10.2f}\n")

        # 统计信息
        f.write("\n" + "="*100 + "\n")
        f.write("统计摘要\n")
        f.write("="*100 + "\n\n")

        ranks = [r['rank'] for r in results]
        percentiles = [r['percentile'] for r in results]

        f.write(f"排名统计:\n")
        f.write(f"  最高排名 (最好): {min(ranks)}\n")
        f.write(f"  最低排名 (最差): {max(ranks)}\n")
        f.write(f"  平均排名: {np.mean(ranks):.1f}\n")
        f.write(f"  中位数排名: {np.median(ranks):.1f}\n\n")

        f.write(f"分位数统计:\n")
        f.write(f"  最好 (Top %): {min(percentiles):.2f}%\n")
        f.write(f"  最差 (Bottom %): {max(percentiles):.2f}%\n")
        f.write(f"  平均: {np.mean(percentiles):.2f}%\n")
        f.write(f"  中位数: {np.median(percentiles):.2f}%\n\n")

        f.write(f"Top 10%内的训练样本数: {sum(1 for p in percentiles if p <= 10)}\n")
        f.write(f"Top 20%内的训练样本数: {sum(1 for p in percentiles if p <= 20)}\n")
        f.write(f"Top 50%内的训练样本数: {sum(1 for p in percentiles if p <= 50)}\n")

    print(f"\n结果已保存到: {output_file}")

    # 在终端也打印摘要
    print("\n" + "="*80)
    print("统计摘要")
    print("="*80)

    ranks = [r['rank'] for r in results]
    percentiles = [r['percentile'] for r in results]

    print(f"排名: 最好={min(ranks)}, 最差={max(ranks)}, 平均={np.mean(ranks):.1f}")
    print(f"分位数: 最好={min(percentiles):.2f}%, 最差={max(percentiles):.2f}%, 平均={np.mean(percentiles):.2f}%")
    print(f"Top 10%内: {sum(1 for p in percentiles if p <= 10)}/{len(results)} 样本")
    print(f"Top 20%内: {sum(1 for p in percentiles if p <= 20)}/{len(results)} 样本")
    print(f"Top 50%内: {sum(1 for p in percentiles if p <= 50)}/{len(results)} 样本")

if __name__ == '__main__':
    main()
