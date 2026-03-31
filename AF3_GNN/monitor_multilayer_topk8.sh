#!/bin/bash

# 监控多层ESM2 + Top-K=8训练进度

LOG_DIR="logs/multilayer_topk8"
RESULT_DIR="results/multi_seed/multilayer_topk8_mix"

echo "========================================"
echo "监控多层ESM2 + Top-K=8训练进度"
echo "========================================"
echo ""

# 检查运行中的进程
RUNNING=$(ps aux | grep train_multilayer_topk8_single_seed | grep -v grep | wc -l)
echo "运行中的进程: $RUNNING / 8"
echo ""

# 检查已完成的种子
COMPLETED=$(ls $RESULT_DIR/*.json 2>/dev/null | wc -l)
echo "已完成的种子: $COMPLETED / 8"
echo ""

# 显示各个种子的最新进度
echo "各种子训练进度:"
echo "----------------------------------------"
for seed in 42 123 456 789 2023 2024 2025 3407; do
    LOG_FILE="$LOG_DIR/seed_${seed}_gpu*.log"
    if [ -f $LOG_FILE ]; then
        LAST_LINE=$(tail -1 $LOG_FILE 2>/dev/null)
        echo "Seed $seed: $LAST_LINE"
    else
        echo "Seed $seed: 日志文件不存在"
    fi
done
echo ""

# 显示GPU使用情况
echo "GPU使用情况:"
echo "----------------------------------------"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | head -8
echo ""

# 如果所有种子都完成，汇总结果
if [ $COMPLETED -eq 8 ]; then
    echo "========================================"
    echo "所有训练已完成！正在汇总结果..."
    echo "========================================"
    echo ""

    source /data4/huangyanjie/miniconda3/etc/profile.d/conda.sh
    conda activate dl_hw1

    python -c "
import json
import os
import numpy as np

seeds = [42, 123, 456, 789, 2023, 2024, 2025, 3407]
base_path = '$RESULT_DIR'

results = []
for seed in seeds:
    file_path = os.path.join(base_path, f'seed_{seed}.json')
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            results.append((seed, data['mean_rho']))
            print(f'Seed {seed}: {data[\"mean_rho\"]:.3f}')
    except:
        print(f'Seed {seed}: 结果文件不存在')

if results:
    mean_rho = np.mean([r[1] for r in results])
    std_rho = np.std([r[1] for r in results])
    print(f'\n总体平均: {mean_rho:.3f} ± {std_rho:.3f}')
"
fi
