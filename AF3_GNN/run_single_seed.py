"""
单个种子训练脚本 - 用于并行GPU调度
"""

import argparse
from multi_seed_evaluation import train_single_seed
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True, help='GPU ID')
    parser.add_argument('--seed', type=int, required=True, help='随机种子')
    parser.add_argument('--data', type=str, default='data/single_layer_topk12_graph.pkl')
    parser.add_argument('--output_dir', type=str, default='results/multi_seed/seeds')
    parser.add_argument('--use_scalar_mix', action='store_true', help='使用Scalar Mix')
    args = parser.parse_args()

    print(f"[GPU {args.gpu}] 开始训练种子 {args.seed}")

    # 训练
    mean_rho, std_rho, fold_rhos = train_single_seed(
        data_path=args.data,
        random_seed=args.seed,
        use_scalar_mix=args.use_scalar_mix,
        hidden_dim=256,
        num_gnn_layers=2,
        dropout=0.3,
        batch_size=8,
        num_epochs=150,
        lr=0.001,
        patience=30,
        device=f'cuda:{args.gpu}'
    )

    # 保存结果
    result = {
        'seed': args.seed,
        'gpu': args.gpu,
        'mean_rho': mean_rho,
        'within_seed_std': std_rho,
        'fold_rhos': fold_rhos
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f'seed_{args.seed}.json'

    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"[GPU {args.gpu}] 种子 {args.seed} 完成: {mean_rho:.4f} ± {std_rho:.4f}")
    print(f"[GPU {args.gpu}] 结果已保存: {output_file}")

if __name__ == '__main__':
    main()
