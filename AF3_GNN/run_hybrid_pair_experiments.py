"""
并行启动6个混合边特征实验

配置:
- 节点特征: af3_single_only, esm2_af3_combined (2种)
- 边特征: 256D (monomer 128D + with_receptor 128D)
- 随机种子: 42, 123, 456 (3个)
- GPU分配: 2-7 (6个GPU)

总计: 2 × 3 = 6 个实验
"""

import subprocess
import time
from pathlib import Path

def main():
    print("="*100)
    print("混合边特征实验 - 并行启动")
    print("="*100)

    # 实验配置
    experiments = [
        # af3_single_only on GPUs 2, 3, 4
        {'variant': 'af3_single_only', 'seed': 42, 'gpu': 2},
        {'variant': 'af3_single_only', 'seed': 123, 'gpu': 3},
        {'variant': 'af3_single_only', 'seed': 456, 'gpu': 4},

        # esm2_af3_combined on GPUs 5, 6, 7
        {'variant': 'esm2_af3_combined', 'seed': 42, 'gpu': 5},
        {'variant': 'esm2_af3_combined', 'seed': 123, 'gpu': 6},
        {'variant': 'esm2_af3_combined', 'seed': 456, 'gpu': 7},
    ]

    print(f"\n总共 {len(experiments)} 个实验:")
    print(f"  节点特征变体: 2种 (af3_single_only, esm2_af3_combined)")
    print(f"  边特征: 256D (monomer 128D + with_receptor 128D)")
    print(f"  随机种子: 3个 (42, 123, 456)")
    print(f"  GPU分配: 2-7")
    print("="*100)

    # 创建日志目录
    log_dir = Path('logs/hybrid_pair_parallel')
    log_dir.mkdir(parents=True, exist_ok=True)

    # 启动所有实验
    processes = []

    for i, exp in enumerate(experiments, 1):
        variant = exp['variant']
        seed = exp['seed']
        gpu = exp['gpu']

        # 日志文件
        log_file = log_dir / f"{variant}_seed{seed}_gpu{gpu}.log"

        # 构建命令
        cmd = [
            '/data4/huangyanjie/miniconda3/envs/dl_hw1/bin/python3',
            'train_hybrid_pair_5fold.py',
            '--variant', variant,
            '--seed', str(seed),
            '--gpu', str(gpu)
        ]

        print(f"\n[{i}/{len(experiments)}] 启动实验:")
        print(f"  变体: {variant}")
        print(f"  种子: {seed}")
        print(f"  GPU: {gpu}")
        print(f"  日志: {log_file}")

        # 启动进程
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=Path.cwd()
            )

        processes.append({
            'process': process,
            'variant': variant,
            'seed': seed,
            'gpu': gpu,
            'log_file': log_file
        })

        time.sleep(2)  # 间隔2秒启动

    print("\n" + "="*100)
    print(f"✓ 所有 {len(processes)} 个实验已启动！")
    print("="*100)

    print("\n实验列表:")
    print(f"{'编号':<6} {'变体':<25} {'种子':<8} {'GPU':<6} {'日志文件'}")
    print("-"*100)
    for i, p in enumerate(processes, 1):
        print(f"{i:<6} {p['variant']:<25} {p['seed']:<8} {p['gpu']:<6} {p['log_file'].name}")

    print("\n" + "="*100)
    print("监控命令:")
    print("="*100)
    print(f"  # 查看所有日志")
    print(f"  tail -f logs/hybrid_pair_parallel/*.log")
    print()
    print(f"  # GPU使用情况")
    print(f"  nvidia-smi")
    print()
    print(f"  # 检查进程")
    print(f"  ps aux | grep train_hybrid_pair_5fold.py")

    print("\n所有实验将在后台运行，请通过日志文件监控进度。")
    print("="*100)


if __name__ == "__main__":
    main()
