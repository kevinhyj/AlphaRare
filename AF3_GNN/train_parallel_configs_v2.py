"""
GPU并行训练：方案B - 极低Ranking权重配置
配置1: MSE 0.95 + Ranking 0.05
配置2: MSE 0.90 + Ranking 0.10
配置3: MSE 0.85 + Ranking 0.15

关键改进:
- Ranking权重降低到5-15% (之前是40-60%)
- diff_threshold从0.5提高到1.5
- margin从0.5提高到1.0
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
    训练单个配置的函数，在指定GPU上运行
    """
    try:
        # 设置当前进程使用的GPU
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')

        print(f"\n[Config {config_id}] 开始训练")
        print(f"[Config {config_id}] MSE={mse_weight}, Ranking={ranking_weight}")
        print(f"[Config {config_id}] diff_threshold={diff_threshold}, margin={margin}")
        print(f"[Config {config_id}] GPU={gpu_id}, 设备={device}")

        # 损失函数配置
        loss_config = {
            'mse_weight': mse_weight,
            'ranking_weight': ranking_weight,
            'margin': margin,
            'diff_threshold': diff_threshold,
            'use_listwise': False
        }

        # 创建输出目录
        output_dir = Path(f'results/seed42_hybrid_v2_mse{int(mse_weight*100)}rank{int(ranking_weight*100)}_topk8')
        output_dir.mkdir(parents=True, exist_ok=True)

        # 5-Fold交叉验证
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        val_rhos = []
        val_ranges = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(all_data), 1):
            print(f"\n[Config {config_id}] Fold {fold_idx}/5")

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
                    print(f"[Config {config_id}] Fold {fold_idx} Epoch {epoch+1:3d}: "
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
                    print(f"[Config {config_id}] Fold {fold_idx} Early stopping at epoch {epoch+1}")
                    break

            val_rhos.append(best_val_rho)
            val_ranges.append(val_range)
            print(f"[Config {config_id}] Fold {fold_idx} 完成: Best Val Rho = {best_val_rho:.4f}, Range = {val_range:.3f}")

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

        print(f"\n[Config {config_id}] ✓ 训练完成!")
        print(f"[Config {config_id}] 平均 Spearman = {np.mean(val_rhos):.4f} ± {np.std(val_rhos):.4f}")
        print(f"[Config {config_id}] 平均预测范围 = {np.mean(val_ranges):.3f}")

        # 将结果放入队列
        result_queue.put({
            'config_id': config_id,
            'summary': summary,
            'success': True
        })

    except Exception as e:
        print(f"\n[Config {config_id}] ✗ 训练出错: {str(e)}")
        import traceback
        traceback.print_exc()
        result_queue.put({
            'config_id': config_id,
            'error': str(e),
            'success': False
        })


def main():
    print("="*80)
    print("GPU并行训练 v2: 极低Ranking权重配置")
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

    # 加载数据
    data_file = Path('data/single_layer_topk8_graph.pkl')
    print(f"加载数据: {data_file}")
    with open(data_file, 'rb') as f:
        all_data = pickle.load(f)
    print(f"总样本数: {len(all_data)}\n")

    # 三个配置 - 极低Ranking权重
    configs = [
        {'id': 1, 'mse_weight': 0.95, 'ranking_weight': 0.05,
         'diff_threshold': 1.5, 'margin': 1.0, 'gpu_id': 0},
        {'id': 2, 'mse_weight': 0.90, 'ranking_weight': 0.10,
         'diff_threshold': 1.5, 'margin': 1.0, 'gpu_id': 1 if num_gpus > 1 else 0},
        {'id': 3, 'mse_weight': 0.85, 'ranking_weight': 0.15,
         'diff_threshold': 1.5, 'margin': 1.0, 'gpu_id': 2 if num_gpus > 2 else 0},
    ]

    print("配置概览:")
    print("-" * 80)
    print(f"{'Config':<8} {'MSE':<6} {'Rank':<6} {'Threshold':<10} {'Margin':<8} {'GPU':<4}")
    print("-" * 80)
    for cfg in configs:
        print(f"{cfg['id']:<8} {cfg['mse_weight']:<6.2f} {cfg['ranking_weight']:<6.2f} "
              f"{cfg['diff_threshold']:<10.1f} {cfg['margin']:<8.1f} {cfg['gpu_id']:<4}")
    print()

    print("相比v1的改进:")
    print("  ✓ Ranking权重降低: 5-15% (v1是40-60%)")
    print("  ✓ diff_threshold增大: 1.5 (v1是0.5)")
    print("  ✓ margin增大: 1.0 (v1是0.5)")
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

    # 显示对比结果
    print("\n" + "="*80)
    print("所有配置训练完成!")
    print("="*80)
    print(f"总耗时: {elapsed_time/60:.1f} 分钟")
    print()

    print("="*80)
    print("结果对比")
    print("="*80)
    print()

    successful_results = [r for r in results if r['success']]
    successful_results.sort(key=lambda x: x['config_id'])

    if successful_results:
        print(f"{'配置':<10} {'MSE':<6} {'Rank':<6} {'Spearman':<20} {'预测范围':<12}")
        print("-"*80)

        for result in successful_results:
            summary = result['summary']
            print(f"Config {summary['config_id']:<3} "
                  f"{summary['mse_weight']:<6.2f} "
                  f"{summary['ranking_weight']:<6.2f} "
                  f"{summary['mean_spearman']:.4f}±{summary['std_spearman']:.4f}    "
                  f"{summary['mean_range']:<12.3f}")

        print()

        # 找出最佳配置
        best_config = max(successful_results, key=lambda x: x['summary']['mean_spearman'])
        print(f"🏆 最佳配置: Config {best_config['config_id']}")
        print(f"   MSE权重: {best_config['summary']['mse_weight']}")
        print(f"   Ranking权重: {best_config['summary']['ranking_weight']}")
        print(f"   Spearman: {best_config['summary']['mean_spearman']:.4f}")
        print(f"   预测范围: {best_config['summary']['mean_range']:.3f}")

        # 对比原MSE模型和v1结果
        print()
        print("="*80)
        print("与原模型和v1配置对比")
        print("="*80)
        print()

        original_mse_rho = 0.5976
        original_mse_range = 0.034

        print(f"原MSE模型: Spearman={original_mse_rho:.4f}, 预测范围={original_mse_range:.3f}")
        print()

        print("v2配置 (本次):")
        for r in successful_results:
            summary = r['summary']
            spearman_diff = summary['mean_spearman'] - original_mse_rho
            range_improvement = summary['mean_range'] / original_mse_range
            symbol = "✓" if spearman_diff >= -0.05 else "✗"
            print(f"  {symbol} Config {summary['config_id']}: "
                  f"Spearman {spearman_diff:+.4f}, 范围扩大 {range_improvement:.1f}x")

        print()
        print("v1配置 (之前):")
        print("  ✗ Config 1 (MSE 0.4): Spearman -0.2738, 范围扩大 45.0x")
        print("  ✗ Config 2 (MSE 0.5): Spearman -0.3214, 范围扩大 40.3x")
        print("  ✗ Config 3 (MSE 0.6): Spearman -0.1476, 范围扩大 33.5x")

    print()
    print("="*80)
    print("训练完成! 模型已保存到:")
    for cfg in configs:
        dir_name = f"results/seed42_hybrid_v2_mse{int(cfg['mse_weight']*100)}rank{int(cfg['ranking_weight']*100)}_topk8"
        print(f"  Config {cfg['id']}: {dir_name}/")
    print("="*80)


if __name__ == "__main__":
    # 设置多进程启动方式
    mp.set_start_method('spawn', force=True)
    main()
