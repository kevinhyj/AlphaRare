"""
并行启动9个with_receptor实验

实验矩阵:
- 3种节点特征 (esm2_only, af3_single_only, esm2_af3_combined)
- 3个随机种子 (42, 123, 456)
- Total: 3 × 3 = 9个实验

GPU分配:
- 每个实验独占一个GPU (GPU 0-8)
"""

import subprocess
import time
from pathlib import Path
from datetime import datetime


def main():
    print("="*80)
    print("启动 with_receptor 并行实验")
    print("="*80)
    print(f"开始时间: {datetime.now()}\n")

    # 实验配置
    variants = ['esm2_only', 'af3_single_only', 'esm2_af3_combined']
    seeds = [42, 123, 456]

    # 生成所有实验组合
    experiments = []
    gpu_id = 0

    for variant in variants:
        for seed in seeds:
            experiments.append({
                'variant': variant,
                'seed': seed,
                'gpu': gpu_id
            })
            gpu_id += 1

    print(f"总实验数: {len(experiments)}")
    print(f"使用GPU: 0-{len(experiments)-1}\n")

    # 打印实验列表
    print("实验列表:")
    print("-"*80)
    print(f"{'#':<4} {'变体':<25} {'种子':<8} {'GPU':<5}")
    print("-"*80)

    for i, exp in enumerate(experiments, 1):
        print(f"{i:<4} {exp['variant']:<25} {exp['seed']:<8} {exp['gpu']:<5}")

    print("-"*80)
    print()

    # 确认启动
    response = input("确认启动所有实验? (y/n): ")
    if response.lower() != 'y':
        print("取消启动")
        return

    # 创建日志目录
    log_dir = Path('logs/with_receptor_parallel')
    log_dir.mkdir(parents=True, exist_ok=True)

    # 启动所有实验
    processes = []

    print("\n启动实验...")
    print("="*80)

    for i, exp in enumerate(experiments, 1):
        variant = exp['variant']
        seed = exp['seed']
        gpu = exp['gpu']

        # 日志文件
        log_file = log_dir / f"{variant}_seed{seed}_gpu{gpu}.log"

        # 构建命令
        cmd = [
            '/data4/huangyanjie/miniconda3/envs/dl_hw1/bin/python3',
            'train_with_receptor_5fold.py',
            '--variant', variant,
            '--seed', str(seed),
            '--gpu', str(gpu)
        ]

        # 启动进程
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=Path(__file__).parent
            )

        processes.append({
            'id': i,
            'variant': variant,
            'seed': seed,
            'gpu': gpu,
            'process': process,
            'log_file': log_file
        })

        print(f"✓ 启动实验 {i}/{len(experiments)}: {variant} (seed={seed}, GPU={gpu})")
        print(f"  日志: {log_file}")

        # 稍微延迟，避免同时加载
        time.sleep(2)

    print("="*80)
    print(f"\n✓ 所有{len(experiments)}个实验已启动!")
    print(f"\n监控日志: tail -f logs/with_receptor_parallel/*.log")

    # 等待所有进程完成
    print("\n等待实验完成...")
    print("(按 Ctrl+C 可以中断等待，但实验会继续在后台运行)\n")

    try:
        while True:
            # 检查进程状态
            running = []
            completed = []

            for exp_info in processes:
                poll = exp_info['process'].poll()
                if poll is None:
                    running.append(exp_info)
                else:
                    completed.append(exp_info)

            # 打印状态
            print(f"\r运行中: {len(running)}/{len(experiments)} | 完成: {len(completed)}/{len(experiments)}", end='', flush=True)

            # 所有完成
            if len(completed) == len(experiments):
                print("\n")
                break

            time.sleep(10)

    except KeyboardInterrupt:
        print("\n\n中断等待，实验继续在后台运行")
        print(f"查看进程: ps aux | grep train_with_receptor_5fold.py")
        return

    # 完成汇总
    print("="*80)
    print("所有实验完成!")
    print("="*80)
    print(f"完成时间: {datetime.now()}\n")

    print("实验状态:")
    print("-"*80)
    print(f"{'#':<4} {'变体':<25} {'种子':<8} {'GPU':<5} {'状态':<10}")
    print("-"*80)

    for exp_info in processes:
        returncode = exp_info['process'].returncode
        status = "成功 ✓" if returncode == 0 else f"失败 (code={returncode})"

        print(f"{exp_info['id']:<4} {exp_info['variant']:<25} "
              f"{exp_info['seed']:<8} {exp_info['gpu']:<5} {status:<10}")

    print("-"*80)

    # 检查结果文件
    print("\n结果文件:")
    results_dir = Path('results')

    for exp in experiments:
        result_dir = results_dir / f"with_receptor_{exp['variant']}_seed{exp['seed']}"
        summary_file = result_dir / 'summary.pkl'

        if summary_file.exists():
            print(f"✓ {result_dir.name}")
        else:
            print(f"✗ {result_dir.name} (未找到summary.pkl)")

    print("\n下一步: 运行结果分析")
    print("  python3 analyze_with_receptor_results.py")


if __name__ == "__main__":
    main()
