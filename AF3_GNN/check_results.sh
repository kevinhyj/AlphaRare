#!/bin/bash

echo "=========================================="
echo "可学习边打分器训练状态检查"
echo "=========================================="
echo ""

# 检查进程
echo "【训练进程】"
if ps aux | grep "train_learnable_topk" | grep -v grep > /dev/null; then
    echo "✅ 训练正在运行中..."
    ps aux | grep "train_learnable_topk" | grep -v grep | awk '{print "  PID:", $2, "  CPU:", $3"%", "  运行时间:", $10}'
else
    echo "⏹️  训练已完成或未运行"
fi
echo ""

# 检查结果文件
echo "【结果文件】"
if [ -f "results/learnable_topk/linear_topk8_seed42.json" ]; then
    echo "✅ 结果文件已生成！"
    echo ""
    cat results/learnable_topk/linear_topk8_seed42.json
    echo ""
    echo "----------------------------------------"
    echo "对比："
    echo "  Baseline (旧对齐): Val Rho = 0.4902"
    echo "  可学习边打分器:    Val Rho = $(grep 'mean_rho' results/learnable_topk/linear_topk8_seed42.json | cut -d':' -f2 | cut -d',' -f1)"
else
    echo "⏳ 结果文件尚未生成，训练中..."
fi
echo ""

# 检查日志
echo "【最新日志（最后20行）】"
if [ -f "logs/learnable_linear_correct.log" ]; then
    tail -20 logs/learnable_linear_correct.log
else
    echo "日志文件不存在"
fi
echo ""
echo "=========================================="
