"""
使用Config 3 (MSE 0.85 + Ranking 0.15) 的5-fold模型
对10,874个候选序列进行集成预测
"""

import numpy as np
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from optimized_gnn_models import OptimizedGNN


class GraphDataset(Dataset):
    def __init__(self, graph_data_list):
        self.graphs = graph_data_list

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        return {
            'node_features': torch.FloatTensor(graph['node_features']),
            'edge_index': torch.LongTensor(graph['edge_index']),
            'edge_features': torch.FloatTensor(graph['edge_features']),
            'name': graph['name']
        }


def collate_fn(batch):
    max_seq_len = max(item['node_features'].shape[0] for item in batch)
    max_num_edges = max(item['edge_index'].shape[1] for item in batch)
    batch_size = len(batch)
    node_dim = batch[0]['node_features'].shape[-1]
    edge_dim = batch[0]['edge_features'].shape[-1]

    padded_nodes = torch.zeros(batch_size, max_seq_len, node_dim)
    padded_edge_index = torch.zeros(batch_size, 2, max_num_edges, dtype=torch.long)
    padded_edge_features = torch.zeros(batch_size, max_num_edges, edge_dim)
    num_edges_list = []

    for i, item in enumerate(batch):
        seq_len = item['node_features'].shape[0]
        num_edges = item['edge_index'].shape[1]
        padded_nodes[i, :seq_len] = item['node_features']
        padded_edge_index[i, :, :num_edges] = item['edge_index']
        padded_edge_features[i, :num_edges] = item['edge_features']
        num_edges_list.append(num_edges)

    num_edges_tensor = torch.LongTensor(num_edges_list)
    names = [item['name'] for item in batch]

    return {
        'node_features': padded_nodes,
        'edge_index': padded_edge_index,
        'edge_features': padded_edge_features,
        'num_edges': num_edges_tensor,
        'names': names
    }


def load_model(model_path, device):
    """加载单个fold的模型"""
    checkpoint = torch.load(model_path, map_location=device)

    model = OptimizedGNN(
        num_esm2_layers=1,
        esm2_dim=1280,
        edge_dim=128,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.3,
        use_scalar_mix=False
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, checkpoint.get('val_rho', 0), checkpoint.get('val_range', 0)


def predict_with_model(model, data_loader, device):
    """使用单个模型进行预测"""
    all_predictions = []
    all_names = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="预测中", leave=False):
            node_features = batch['node_features'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_features = batch['edge_features'].to(device)
            num_edges = batch['num_edges'].to(device)

            predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()

            all_predictions.extend(predictions.cpu().numpy())
            all_names.extend(batch['names'])

    return np.array(all_predictions), all_names


def main():
    print("="*80)
    print("使用Config 3 (MSE 0.85 + Ranking 0.15) 预测候选序列")
    print("="*80)
    print()

    # 设备设置
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # 加载候选序列数据
    candidates_file = Path('../Candidates_Prediction/candidates_topk8_graph.pkl')
    print(f"加载候选序列数据: {candidates_file}")
    with open(candidates_file, 'rb') as f:
        candidates_data = pickle.load(f)
    print(f"候选序列数量: {len(candidates_data)}")
    print()

    # 创建数据加载器
    dataset = GraphDataset(candidates_data)
    data_loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # 加载5个fold的模型
    model_dir = Path('results/seed42_hybrid_v2_mse85rank15_topk8')
    fold_predictions = []

    print("加载并使用5个fold模型进行预测...")
    print("-"*80)

    for fold_idx in range(1, 6):
        model_path = model_dir / f'fold{fold_idx}_best.pth'
        print(f"\nFold {fold_idx}:")
        print(f"  模型路径: {model_path}")

        model, val_rho, val_range = load_model(model_path, device)
        print(f"  验证集 Spearman: {val_rho:.4f}")
        print(f"  验证集预测范围: {val_range:.3f}")

        predictions, names = predict_with_model(model, data_loader, device)
        fold_predictions.append(predictions)

        print(f"  预测范围: [{predictions.min():.4f}, {predictions.max():.4f}]")
        print(f"  预测跨度: {predictions.max() - predictions.min():.4f}")

    # 集成预测 - 取平均
    print("\n" + "="*80)
    print("5-Fold集成预测")
    print("="*80)

    fold_predictions = np.array(fold_predictions)  # [5, num_samples]
    ensemble_predictions = fold_predictions.mean(axis=0)
    prediction_std = fold_predictions.std(axis=0)

    print(f"集成预测统计:")
    print(f"  样本数: {len(ensemble_predictions)}")
    print(f"  预测范围: [{ensemble_predictions.min():.4f}, {ensemble_predictions.max():.4f}]")
    print(f"  预测跨度: {ensemble_predictions.max() - ensemble_predictions.min():.4f}")
    print(f"  平均标准差: {prediction_std.mean():.4f}")
    print()

    # 对比原MSE模型的预测范围
    original_range = 0.034
    current_range = ensemble_predictions.max() - ensemble_predictions.min()
    expansion_factor = current_range / original_range

    print(f"与原MSE模型对比:")
    print(f"  原模型预测范围: {original_range:.3f}")
    print(f"  当前模型预测范围: {current_range:.3f}")
    print(f"  范围扩大倍数: {expansion_factor:.1f}x")
    print()

    # 保存结果
    results_df = pd.DataFrame({
        'mutation_id': names,
        'predicted_activity': ensemble_predictions,
        'prediction_std': prediction_std,
        'fold1_pred': fold_predictions[0],
        'fold2_pred': fold_predictions[1],
        'fold3_pred': fold_predictions[2],
        'fold4_pred': fold_predictions[3],
        'fold5_pred': fold_predictions[4]
    })

    # 按预测活性排序
    results_df = results_df.sort_values('predicted_activity', ascending=False).reset_index(drop=True)

    # 保存完整结果
    output_file = Path('../Candidates_Prediction/ensemble_5fold_predictions_hybrid_v2_config3.csv')
    results_df.to_csv(output_file, index=False)
    print(f"完整结果已保存到: {output_file}")

    # 保存Top-100
    top100_file = Path('../Candidates_Prediction/top100_candidates_hybrid_v2_config3.csv')
    results_df.head(100).to_csv(top100_file, index=False)
    print(f"Top-100结果已保存到: {top100_file}")

    print()
    print("="*80)
    print("Top-10 预测结果")
    print("="*80)
    print()
    print(f"{'排名':<6} {'突变ID':<15} {'预测活性':<12} {'标准差':<10}")
    print("-"*80)

    for idx, row in results_df.head(10).iterrows():
        print(f"{idx+1:<6} {row['mutation_id']:<15} {row['predicted_activity']:<12.4f} {row['prediction_std']:<10.4f}")

    print()
    print("="*80)
    print("预测完成!")
    print("="*80)


if __name__ == "__main__":
    main()
