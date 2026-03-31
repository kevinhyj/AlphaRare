#!/bin/bash
# 监控+NTD_FL训练进度

PID=3247899
LOG_FILE="ntdfl_seed42.log"
RESULTS_DIR="results/ntdfl_seed42_hybrid_mse85rank15_topk8"

echo "=================================="
echo "监控+NTD_FL训练 (PID: $PID)"
echo "=================================="
echo

# 检查进程状态
if ps -p $PID > /dev/null 2>&1; then
    echo "✓ 训练进程运行中"
    ps -p $PID -o pid,etime,%cpu,%mem,cmd
    echo
else
    echo "✗ 训练进程已结束"
    echo
fi

# 显示最新日志
echo "最新日志:"
echo "----------"
tail -20 $LOG_FILE 2>/dev/null || echo "日志文件未找到或为空"
echo

# 检查保存的模型
echo "已保存的模型:"
echo "-------------"
if [ -d "$RESULTS_DIR" ]; then
    ls -lh $RESULTS_DIR/*.pth 2>/dev/null | awk '{print $9, $5}' || echo "暂无模型文件"
else
    echo "输出目录尚未创建"
fi
echo

# GPU使用情况
echo "GPU使用情况 (cuda:0):"
echo "-------------------"
nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
    awk '{printf "GPU利用率: %s%%  显存: %s / %s MB\n", $1, $2, $3}'
echo

echo "=================================="
echo "提示: 训练大约需要5-10分钟完成5个fold"
echo "可以持续运行此脚本监控: watch -n 10 ./monitor_ntdfl_training.sh"
echo "=================================="
