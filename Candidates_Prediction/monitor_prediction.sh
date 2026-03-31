#!/bin/bash
# 监控5-fold集成预测进度

LOG_FILE="/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/ensemble_5fold_prediction.log"

echo "========================================="
echo "5-Fold集成预测进度监控"
echo "========================================="
echo ""

# 显示最新的进度
echo "最新进度:"
tail -5 "$LOG_FILE" | grep "预测进度"

echo ""
echo "---"
echo ""

# 预测完成情况
if grep -q "预测完成!" "$LOG_FILE" 2>/dev/null; then
    echo "✓ 预测已完成!"
    echo ""
    tail -100 "$LOG_FILE" | grep -A 50 "预测完成"
else
    echo "⏳ 预测进行中..."

    # 估算剩余时间
    LATEST_LINE=$(tail -1 "$LOG_FILE" | grep "预测进度")
    if [ -n "$LATEST_LINE" ]; then
        echo ""
        echo "当前状态: $LATEST_LINE"
    fi
fi

echo ""
echo "========================================="
echo "使用方法: watch -n 5 bash $0"
echo "========================================="
