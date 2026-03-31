#!/bin/bash
# 监控并行训练进度

LOG_FILE="/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/train_parallel_configs.log"

echo "=========================================="
echo "GPU并行训练监控"
echo "=========================================="
echo ""

# 检查进程
if ps aux | grep -v grep | grep "train_parallel_configs.py" > /dev/null; then
    echo "✓ 训练进程正在运行"
    echo ""
else
    echo "✗ 训练进程未运行"
    echo ""
fi

# GPU使用情况
echo "=========================================="
echo "GPU使用情况"
echo "=========================================="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader | head -3
echo ""

# 各配置的最新进度
echo "=========================================="
echo "各配置最新进度"
echo "=========================================="
echo ""

for i in 1 2 3; do
    echo "Config $i (MSE=$(echo "scale=1; $((10-$i+1))/10" | bc), Ranking=$(echo "scale=1; $((8+$i))/10" | bc)):"
    grep "\[Config $i\]" $LOG_FILE | tail -3
    echo ""
done

# 显示已完成的Fold
echo "=========================================="
echo "已完成的Fold"
echo "=========================================="
grep "完成: Best Val Rho" $LOG_FILE | tail -15
echo ""

echo "提示: 使用 'tail -f train_parallel_configs.log' 实时查看日志"
