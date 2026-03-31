"""
监控训练进度

用法：python check_training_progress.py
"""

import os
import json
from pathlib import Path
from datetime import datetime

def check_progress():
    print("=" * 80)
    print("训练进度监控")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print()

    # 检查进程状态
    print("【进程状态】")
    os.system("ps aux | grep -E '(train_baseline|train_learnable)' | grep python | grep -v grep | awk '{print $2, $3, $11, $12, $13, $14, $15}'")
    print()

    # 检查结果文件
    print("【结果文件】")
    results_dir = Path('results')

    if results_dir.exists():
        # Baseline修正版
        baseline_dir = results_dir / 'baseline_fixed_seed42'
        if baseline_dir.exists():
            json_files = list(baseline_dir.glob('*.json'))
            if json_files:
                latest = max(json_files, key=lambda x: x.stat().st_mtime)
                with open(latest, 'r') as f:
                    result = json.load(f)
                print(f"✅ Baseline修正版:")
                print(f"   文件: {latest.name}")
                if 'mean_val_rho' in result:
                    print(f"   Mean Val Rho: {result['mean_val_rho']:.4f} ± {result.get('std_val_rho', 0):.4f}")
                    print(f"   Fold结果: {result.get('fold_val_rhos', [])}")
            else:
                print("⏳ Baseline修正版: 训练中...")
        else:
            print("⏳ Baseline修正版: 未开始或目录不存在")

        # 可学习边打分器
        learnable_dir = results_dir / 'learnable_topk'
        if learnable_dir.exists():
            json_files = list(learnable_dir.glob('*seed42.json'))
            if json_files:
                for json_file in json_files:
                    with open(json_file, 'r') as f:
                        result = json.load(f)
                    print(f"\n✅ 可学习边打分器 ({result.get('config', 'unknown')}):")
                    print(f"   文件: {json_file.name}")
                    if 'mean_rho' in result:
                        print(f"   Mean Val Rho: {result['mean_rho']:.4f} ± {result.get('std_rho', 0):.4f}")
                        print(f"   Fold结果: {result.get('fold_rhos', [])}")
            else:
                print("⏳ 可学习边打分器: 训练中...")
        else:
            print("⏳ 可学习边打分器: 未开始或目录不存在")
    else:
        print("⚠️  results目录不存在")

    print()
    print("=" * 80)

if __name__ == '__main__':
    check_progress()
