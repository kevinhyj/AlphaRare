"""
快速验证新训练的seed 42模型(使用正确的weight_decay)
只测试已完成的fold
"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import torch
import pickle
from pathlib import Path
from optimized_gnn_models import OptimizedGNN
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

def main():
    print("="*70)
    print("快速验证新训练的Seed 42模型")
    print("="*70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}\n")

    # 加载训练数据
    data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl')
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    print(f"数据集大小: {len(data)} 个样本\n")

    # 5-fold划分(使用训练时相同的seed 42)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    model_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/seed42_single_layer_topk8')

    # 检查哪些fold已完成
    available_folds = []
    for fold_idx in range(1, 6):
        model_path = model_dir / f'fold{fold_idx}_best.pth'
        if model_path.exists():
            available_folds.append(fold_idx)

    print(f"已完成的fold: {available_folds}\n")

    # 测试每个已完成的fold
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(data), 1):
        if fold_idx not in available_folds:
            print(f"Fold {fold_idx}: 训练中...\n")
            continue

        model_path = model_dir / f'fold{fold_idx}_best.pth'

        # 加载模型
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

        # 验证集预测
        val_preds = []
        val_trues = []

        for idx in val_idx:
            graph_data = data[idx]

            node_features = torch.FloatTensor(graph_data['node_features']).unsqueeze(0).to(device)
            edge_index = torch.LongTensor(graph_data['edge_index']).unsqueeze(0).to(device)
            edge_features = torch.FloatTensor(graph_data['edge_features']).unsqueeze(0).to(device)
            num_edges = torch.tensor([graph_data['edge_index'].shape[1]]).to(device)

            with torch.no_grad():
                pred = model(node_features, edge_index, edge_features, num_edges)

            val_preds.append(pred.cpu().item())
            val_trues.append(graph_data['label'])

        # 计算相关性
        rho, p_value = spearmanr(val_trues, val_preds)

        print(f"Fold {fold_idx}:")
        print(f"  验证集样本数: {len(val_idx)}")
        print(f"  真实值范围: [{min(val_trues):.3f}, {max(val_trues):.3f}]")
        print(f"  预测值范围: [{min(val_preds):.3f}, {max(val_preds):.3f}]")
        print(f"  Spearman Rho: {rho:.4f} (p={p_value:.4e})")
        print(f"  JSON记录值: ", end="")

        # 显示对应的JSON记录值
        json_rhos = [0.738, 0.607, 0.857, 0.464, 0.750]
        print(f"{json_rhos[fold_idx-1]:.4f}")
        print()

if __name__ == '__main__':
    main()
