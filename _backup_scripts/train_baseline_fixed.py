"""
训练修正对齐后的baseline模型 (single_layer_topk8)

对比：
- 旧版baseline（错误对齐）: Val Rho = 0.4902
- 新版baseline（修正对齐）: Val Rho = ?

作者：Claude Code
日期：2025-11-12
"""

import sys
sys.path.append('.')

from train_optimized_gnn import train_with_cross_validation
from pathlib import Path
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    parser.add_argument('--epochs', type=int, default=150, help='训练轮数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    data_base = Path('data')
    results_base = Path('results')
    results_base.mkdir(exist_ok=True)

    print("=" * 80)
    print("训练修正对齐后的 Baseline 模型")
    print("配置: 单层ESM2 (layer 32) + Top-K=8 稀疏图")
    print(f"GPU: {args.gpu}, Epochs: {args.epochs}, Seed: {args.seed}")
    print("=" * 80)
    print()

    # 训练参数
    config = {
        'data_path': data_base / 'single_layer_topk8_graph.pkl',
        'output_dir': results_base / f'baseline_fixed_seed{args.seed}',
        'use_scalar_mix': False,
        'hidden_dim': 256,
        'num_gnn_layers': 2,
        'dropout': 0.3,
        'batch_size': 8,
        'num_epochs': args.epochs,
        'lr': 0.001,
        'patience': 30,
        'device': f'cuda:{args.gpu}'
    }

    # 训练
    results = train_with_cross_validation(**config)

    # 打印总结
    print("\n" + "=" * 80)
    print("训练完成！")
    print("=" * 80)
    print(f"平均验证集 Rho: {results['mean_val_rho']:.4f} ± {results['std_val_rho']:.4f}")
    print(f"各Fold结果: {[f'{r:.4f}' for r in results['fold_val_rhos']]}")
    print(f"\n结果已保存到: {config['output_dir']}")
    print("=" * 80)

    return results

if __name__ == '__main__':
    main()
