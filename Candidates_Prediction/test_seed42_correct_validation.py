"""
使用seed 42模型对36个训练样本进行正确的验证预测
每个样本只用对应fold的模型预测(该模型没有在该样本上训练)
"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
import pickle
from pathlib import Path
from optimized_gnn_models import OptimizedGNN
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

def main():
    print("="*70)
    print("使用Seed 42模型对36个训练样本进行正确的验证预测")
    print("每个样本只用对应fold的模型预测")
    print("="*70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}\n")

    # 加载训练数据
    data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl')
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    print(f"数据集大小: {len(data)} 个样本\n")

    # 5-fold划分(使用与训练时相同的seed 42)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    results = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(data), 1):
        print(f"处理 Fold {fold_idx}, 验证集样本: {len(val_idx)} 个")

        # 加载该fold的模型
        model_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/seed42_single_layer_topk8')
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

        # 对该fold的验证样本进行预测
        for idx in val_idx:
            graph_data = data[idx]
            protein_id = graph_data['name']
            true_value = graph_data['label']

            try:
                # 准备输入
                node_features = torch.FloatTensor(graph_data['node_features']).unsqueeze(0).to(device)
                edge_index = torch.LongTensor(graph_data['edge_index']).unsqueeze(0).to(device)
                edge_features = torch.FloatTensor(graph_data['edge_features']).unsqueeze(0).to(device)
                num_edges = torch.tensor([graph_data['edge_index'].shape[1]]).to(device)

                # 预测
                with torch.no_grad():
                    pred = model(node_features, edge_index, edge_features, num_edges)
                pred_value = pred.cpu().item()

                results.append({
                    'Fold': fold_idx,
                    'ProteinID': protein_id,
                    'True_Value': true_value,
                    'Predicted_Value': pred_value
                })

            except Exception as e:
                print(f"  Error for {protein_id}: {e}")
                continue

    # 结果分析
    df_results = pd.DataFrame(results)

    print("\n" + "="*70)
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

    # 计算总体相关性
    rho, p_value = spearmanr(df_results['True_Value'], df_results['Predicted_Value'])
    print(f"\n总体 Spearman相关系数: {rho:.4f} (p={p_value:.4e})")

    # 计算每个fold的相关性
    print(f"\n各Fold的Spearman相关系数:")
    fold_rhos = []
    for fold in range(1, 6):
        df_fold = df_results[df_results['Fold'] == fold]
        if len(df_fold) > 1:
            rho_fold, _ = spearmanr(df_fold['True_Value'], df_fold['Predicted_Value'])
            fold_rhos.append(rho_fold)
            print(f"  Fold {fold}: {rho_fold:.4f} ({len(df_fold)} 样本)")
        else:
            print(f"  Fold {fold}: N/A ({len(df_fold)} 样本)")

    print(f"\n平均 Fold Spearman: {np.mean(fold_rhos):.4f} (std={np.std(fold_rhos):.4f})")

    print(f"\n详细结果 (按真实值降序):")
    print(df_results[['Fold', 'ProteinID', 'True_Value', 'Predicted_Value']].to_string(index=False))

    # 保存结果
    output_file = Path('seed42_correct_validation_predictions.csv')
    df_results.to_csv(output_file, index=False)
    print(f"\n结果已保存至: {output_file}")

if __name__ == '__main__':
    main()
