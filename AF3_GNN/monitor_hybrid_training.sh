#!/bin/bash
# 监控混合损失训练进度

LOG_FILE="/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/train_hybrid_loss.log"

echo "=========================================="
echo "混合损失训练监控"
echo "=========================================="
echo ""

# 检查进程是否在运行
if ps aux | grep -v grep | grep "train_seed42_hybrid_loss.py" > /dev/null; then
    echo "✓ 训练进程正在运行"
    RUNNING_TIME=$(ps -p $(pgrep -f train_seed42_hybrid_loss.py) -o etime= | tr -d ' ')
    echo "  运行时间: $RUNNING_TIME"
else
    echo "✗ 训练进程未运行"
fi

echo ""
echo "=========================================="
echo "当前训练状态 (最后20行)"
echo "=========================================="
tail -20 $LOG_FILE

echo ""
echo "=========================================="
echo "已完成的Fold"
echo "=========================================="
grep "Best Val Rho:" $LOG_FILE 2>/dev/null || echo "暂无完成的Fold"

echo ""
echo "=========================================="
echo "预测值范围变化 (验证集)"
echo "=========================================="
grep "Val Rho.*Range=" $LOG_FILE | tail -10 | awk '{print $NF}' | sed 's/Range=//' | sed 's/)//' || echo "暂无数据"

echo ""
echo "提示: 使用 'tail -f train_hybrid_loss.log' 实时查看日志"
