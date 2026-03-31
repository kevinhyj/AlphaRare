"""
+NTD_FL预测：8种子并行训练
使用混合损失：MSE 0.85 + Ranking 0.15

针对+NTD_FL数据调整参数:
- +NTD_FL范围: 864-20532 (约20000)
- diff_threshold: 3000 (约15%的数据范围)
- margin: 1000 (约5%的数据范围)
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
from pathlib import Path
import warnings
import multiprocessing as mp
from multiprocessing import Process, Queue
import time
warnings.filterwarnings('ignore')

from optimized_gnn_models import OptimizedGNN
from ranking_losses import HybridLoss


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
            'label': torch.FloatTensor([graph['label']]),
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

    labels = torch.cat([item['label'] for item in batch])
    num_edges_tensor = torch.LongTensor(num_edges_list)

    return {
        'node_features': padded_nodes,
        'edge_index': padded_edge_index,
        'edge_features': padded_edge_features,
        'labels': labels,
        'num_edges': num_edges_tensor
    }


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_mse = 0
    total_ranking = 0

    for batch in loader:
        node_features = batch['node_features'].to(device)
        edge_index = batch['edge_index'].to(device)
        edge_features = batch['edge_features'].to(device)
        labels = batch['labels'].to(device)
        num_edges = batch['num_edges'].to(device)

        optimizer.zero_grad()
        predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
        loss, mse_val, ranking_val = criterion(predictions, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_mse += mse_val
        total_ranking += ranking_val

    num_batches = len(loader)
    return total_loss / num_batches, total_mse / num_batches, total_ranking / num_batches


def evaluate(model, loader, device):
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            node_features = batch['node_features'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_features = batch['edge_features'].to(device)
            num_edges = batch['num_edges'].to(device)
            labels = batch['labels']

            predictions = model(node_features, edge_index, edge_features, num_edges).squeeze()
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)

    rho, _ = spearmanr(all_predictions, all_labels)
    pred_range = all_predictions.max() - all_predictions.min()

    return rho, pred_range, all_predictions, all_labels


def train_single_config(config_id, mse_weight, ranking_weight, gpu_id, all_data,
                       diff_threshold, margin, result_queue):
    """
    训练单个种子的函数，在指定GPU上运行
    config_id现在是种子号
    """
    try:
        # 设置当前进程使用的GPU
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')

        # 设置随机种子
        seed = config_id  # config_id就是种子号
        torch.manual_seed(seed)
        np.random.seed(seed)
        import random
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        print(f"\n[Seed {seed}] 开始训练")
        print(f"[Seed {seed}] MSE={mse_weight}, Ranking={ranking_weight}")
        print(f"[Seed {seed}] diff_threshold={diff_threshold}, margin={margin}")
        print(f"[Seed {seed}] GPU={gpu_id}, 设备={device}")

        # 损失函数配置
        loss_config = {
            'mse_weight': mse_weight,
            'ranking_weight': ranking_weight,
            'margin': margin,
            'diff_threshold': diff_threshold,
            'use_listwise': False
        }

        # 创建输出目录（使用种子号命名）
        output_dir = Path(f'results/ntdfl_seed{seed}_hybrid_mse85rank15_topk8')
        output_dir.mkdir(parents=True, exist_ok=True)

        # 5-Fold交叉验证（使用当前种子）
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        val_rhos = []
        val_ranges = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(all_data), 1):
            print(f"\n[Seed {seed}] Fold {fold_idx}/5")

            train_data = [all_data[i] for i in train_idx]
            val_data = [all_data[i] for i in val_idx]

            train_dataset = GraphDataset(train_data)
            val_dataset = GraphDataset(val_data)

            train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
            val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

            # 创建模型
            model = OptimizedGNN(
                num_esm2_layers=1,
                esm2_dim=1280,
                edge_dim=128,
                hidden_dim=256,
                num_gnn_layers=2,
                dropout=0.3,
                use_scalar_mix=False
            ).to(device)

            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
            criterion = HybridLoss(**loss_config)

            best_val_rho = -1
            patience_counter = 0
            patience = 30

            for epoch in range(150):
                train_loss, train_mse, train_ranking = train_one_epoch(model, train_loader, optimizer, criterion, device)
                train_rho, train_range, _, _ = evaluate(model, train_loader, device)
                val_rho, val_range, _, _ = evaluate(model, val_loader, device)

                if (epoch + 1) % 20 == 0 or epoch == 0:
                    print(f"[Seed {seed}] Fold {fold_idx} Epoch {epoch+1:3d}: "
                          f"Loss={train_loss:.4f} (MSE={train_mse:.4f}, Rank={train_ranking:.4f}), "
                          f"Train Rho={train_rho:.4f} (Range={train_range:.3f}), "
                          f"Val Rho={val_rho:.4f} (Range={val_range:.3f})")

                if val_rho > best_val_rho:
                    best_val_rho = val_rho
                    patience_counter = 0

                    checkpoint = {
                        'model_state_dict': model.state_dict(),
                        'val_rho': val_rho,
                        'val_range': val_range,
                        'loss_config': loss_config,
                        'epoch': epoch
                    }
                    model_path = output_dir / f'fold{fold_idx}_best.pth'
                    torch.save(checkpoint, model_path)
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    print(f"[Seed {seed}] Fold {fold_idx} Early stopping at epoch {epoch+1}")
                    break

            val_rhos.append(best_val_rho)
            val_ranges.append(val_range)
            print(f"[Seed {seed}] Fold {fold_idx} 完成: Best Val Rho = {best_val_rho:.4f}, Range = {val_range:.3f}")

        # 保存摘要
        summary = {
            'config_id': config_id,
            'mse_weight': mse_weight,
            'ranking_weight': ranking_weight,
            'fold_spearman': val_rhos,
            'fold_ranges': val_ranges,
            'mean_spearman': np.mean(val_rhos),
            'std_spearman': np.std(val_rhos),
            'mean_range': np.mean(val_ranges),
            'loss_config': loss_config
        }

        summary_file = output_dir / 'training_summary.pkl'
        with open(summary_file, 'wb') as f:
            pickle.dump(summary, f)

        print(f"\n[Seed {seed}] ✓ 训练完成!")
        print(f"[Seed {seed}] 平均 Spearman = {np.mean(val_rhos):.4f} ± {np.std(val_rhos):.4f}")
        print(f"[Seed {seed}] 平均预测范围 = {np.mean(val_ranges):.3f}")

        # 将结果放入队列
        result_queue.put({
            'config_id': config_id,
            'summary': summary,
            'success': True
        })

    except Exception as e:
        print(f"\n[Seed {seed}] ✗ 训练出错: {str(e)}")
        import traceback
        traceback.print_exc()
        result_queue.put({
            'config_id': config_id,
            'error': str(e),
            'success': False
        })


def main():
    print("="*80)
    print("+NTD_FL预测：8种子并行训练")
    print("="*80)
    print()

    # 检查GPU数量
    num_gpus = torch.cuda.device_count()
    print(f"可用GPU数量: {num_gpus}")

    if num_gpus < 3:
        print(f"警告: 只有{num_gpus}个GPU，将复用GPU运行")

    for i in range(min(3, num_gpus)):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print()

    # 加载+NTD_FL数据（single layer）
    data_file = Path('data/single_layer_topk8_ntdfl_graph.pkl')
    print(f"加载数据: {data_file}")
    with open(data_file, 'rb') as f:
        all_data = pickle.load(f)
    print(f"总样本数: {len(all_data)}")
    print(f"Node features维度: {all_data[0]['node_features'].shape}")

    # 验证+NTD_FL标签
    labels = [item['label'] for item in all_data]
    print(f"+NTD_FL范围: [{min(labels):.0f}, {max(labels):.0f}]")
    print(f"+NTD_FL均值: {np.mean(labels):.0f}\n")

    # 8个种子，全部使用相同的混合损失配置（MSE 0.85 + Ranking 0.15）
    seeds = [42, 123, 456, 789, 2023, 2024, 2025, 3407]
    configs = []
    for i, seed in enumerate(seeds):
        configs.append({
            'id': seed,
            'mse_weight': 0.85,
            'ranking_weight': 0.15,
            'diff_threshold': 3000.0,  # 针对+NTD_FL范围调整
            'margin': 1000.0,           # 针对+NTD_FL范围调整
            'gpu_id': i % 3  # 3个GPU循环使用
        })

    print("8种子配置概览:")
    print("-" * 80)
    print(f"{'Seed':<8} {'MSE':<6} {'Rank':<6} {'Threshold':<10} {'Margin':<8} {'GPU':<4}")
    print("-" * 80)
    for cfg in configs:
        print(f"{cfg['id']:<8} {cfg['mse_weight']:<6.2f} {cfg['ranking_weight']:<6.2f} "
              f"{cfg['diff_threshold']:<10.0f} {cfg['margin']:<8.0f} {cfg['gpu_id']:<4}")
    print()

    print("混合损失配置:")
    print("  MSE权重: 0.85 (主导)")
    print("  Ranking权重: 0.15 (辅助)")
    print("  diff_threshold: 3000 (约15%的+NTD_FL数据范围)")
    print("  margin: 1000 (约5%的+NTD_FL数据范围)")
    print()

    # 创建结果队列
    result_queue = mp.Queue()

    # 启动三个并行进程
    processes = []
    start_time = time.time()

    print("="*80)
    print("开始并行训练...")
    print("="*80)

    for cfg in configs:
        p = Process(
            target=train_single_config,
            args=(cfg['id'], cfg['mse_weight'], cfg['ranking_weight'],
                  cfg['gpu_id'], all_data, cfg['diff_threshold'],
                  cfg['margin'], result_queue)
        )
        p.start()
        processes.append(p)
        time.sleep(2)  # 错开启动时间

    # 等待所有进程完成
    for p in processes:
        p.join()

    elapsed_time = time.time() - start_time

    # 收集结果
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())

    # 显示结果
    print("\n" + "="*80)
    print("+NTD_FL预测：8种子训练完成!")
    print("="*80)
    print(f"总耗时: {elapsed_time/60:.1f} 分钟")
    print()

    print("="*80)
    print("8种子结果汇总")
    print("="*80)
    print()

    successful_results = [r for r in results if r['success']]
    successful_results.sort(key=lambda x: x['config_id'])

    if successful_results:
        print(f"{'种子':<8} {'Spearman (5-fold)':<25} {'预测范围':<15}")
        print("-"*80)

        all_mean_rhos = []
        all_mean_ranges = []

        for result in successful_results:
            summary = result['summary']
            all_mean_rhos.append(summary['mean_spearman'])
            all_mean_ranges.append(summary['mean_range'])
            print(f"Seed {summary['config_id']:<4} "
                  f"{summary['mean_spearman']:.4f} ± {summary['std_spearman']:.4f}         "
                  f"{summary['mean_range']:.1f}")

        print("-"*80)
        print(f"{'平均':<8} {np.mean(all_mean_rhos):.4f} ± {np.std(all_mean_rhos):.4f}         "
              f"{np.mean(all_mean_ranges):.1f}")
        print()

        # 找出最佳和最差种子
        best_seed = max(successful_results, key=lambda x: x['summary']['mean_spearman'])
        worst_seed = min(successful_results, key=lambda x: x['summary']['mean_spearman'])

        print(f"🏆 最佳种子: {best_seed['config_id']}")
        print(f"   Spearman: {best_seed['summary']['mean_spearman']:.4f} ± {best_seed['summary']['std_spearman']:.4f}")
        print(f"   预测范围: {best_seed['summary']['mean_range']:.1f}")
        print()
        print(f"❌ 最差种子: {worst_seed['config_id']}")
        print(f"   Spearman: {worst_seed['summary']['mean_spearman']:.4f} ± {worst_seed['summary']['std_spearman']:.4f}")
        print(f"   预测范围: {worst_seed['summary']['mean_range']:.1f}")

        # 保存8种子汇总结果
        overall_summary = {
            'seeds': [r['config_id'] for r in successful_results],
            'individual_results': successful_results,
            'mean_across_seeds': np.mean(all_mean_rhos),
            'std_across_seeds': np.std(all_mean_rhos),
            'best_seed': best_seed['config_id'],
            'best_performance': best_seed['summary']['mean_spearman'],
            'worst_seed': worst_seed['config_id'],
            'worst_performance': worst_seed['summary']['mean_spearman'],
            'mean_range': np.mean(all_mean_ranges)
        }

        summary_file = Path('results/ntdfl_8seeds_summary.pkl')
        with open(summary_file, 'wb') as f:
            pickle.dump(overall_summary, f)

        print()
        print(f"8种子汇总结果已保存: {summary_file}")

    print()
    print("="*80)
    print("训练完成! 各种子模型已保存到:")
    for cfg in configs:
        dir_name = f"results/ntdfl_seed{cfg['id']}_hybrid_mse85rank15_topk8"
        print(f"  Seed {cfg['id']}: {dir_name}/")
    print("="*80)


if __name__ == "__main__":
    # 设置多进程启动方式
    mp.set_start_method('spawn', force=True)
    main()
