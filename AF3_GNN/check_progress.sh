#!/bin/bash
# 快速检查训练进度

echo "========================================"
echo "并行训练监控 - $(date '+%H:%M:%S')"
echo "========================================"

# 检查进程
worker_count=$(ps aux | grep "spawn_main" | grep multi | wc -l)
echo "运行中的worker进程: $worker_count / 8"

# 检查日志中完成的种子
if [ -f "results/multi_seed/parallel_training.log" ]; then
    completed=$(grep -c "种子.*完成:" results/multi_seed/parallel_training.log 2>/dev/null || echo "0")
    echo "已完成的种子: $completed / 8"
    echo ""
    echo "最新日志（最后10行）:"
    tail -10 results/multi_seed/parallel_training.log
fi

echo ""
echo "========================================"
