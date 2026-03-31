#!/bin/bash
# 监控并行多随机种子训练进度

LOG_FILE="results/multi_seed/parallel_training.log"

echo "========================================"
echo "并行训练监控"
echo "========================================"
echo ""

# 显示GPU使用情况
echo "GPU使用情况:"
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader | grep python | wc -l | xargs echo "  活跃Python进程数:"
echo ""

# 显示训练进度
echo "训练日志最后50行:"
echo "----------------------------------------"
tail -50 "$LOG_FILE"
echo "----------------------------------------"
echo ""

# 统计完成的种子数
completed_seeds=$(grep -c "种子.*完成:" "$LOG_FILE" 2>/dev/null || echo "0")
echo "已完成种子数: $completed_seeds / 10"
echo ""

# 显示当前时间
echo "当前时间: $(date '+%Y-%m-%d %H:%M:%S')"
