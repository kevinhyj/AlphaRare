#!/bin/bash
# 监控多种子训练进度

echo "========================================"
echo "并行训练监控 - $(date '+%H:%M:%S')"
echo "========================================"

# 检查运行中的进程
running=$(ps aux | grep "run_single_seed.py" | grep -v grep | wc -l)
echo "运行中的进程: $running / 8"

# 检查完成的种子（已生成JSON文件）
completed=$(ls -1 results/multi_seed/seeds/*.json 2>/dev/null | wc -l)
echo "已完成的种子: $completed / 8"

if [ $completed -gt 0 ]; then
    echo ""
    echo "已完成的种子:"
    for json_file in results/multi_seed/seeds/*.json; do
        if [ -f "$json_file" ]; then
            seed=$(basename "$json_file" | sed 's/seed_//;s/.json//')
            mean_rho=$(python3 -c "import json; print(json.load(open('$json_file'))['mean_rho'])")
            echo "  种子 $seed: Rho = $mean_rho"
        fi
    done
fi

echo ""
echo "========================================"
