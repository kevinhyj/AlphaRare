#!/bin/bash
# 等待训练完成并输出最终结果

PID=3247899
LOG_FILE="ntdfl_seed42.log"
RESULTS_DIR="results/ntdfl_seed42_hybrid_mse85rank15_topk8"

echo "等待训练完成 (PID: $PID)..."

# 等待进程结束
while ps -p $PID > /dev/null 2>&1; do
    sleep 30
    # 显示进度
    echo -n "."
    # 检查已完成的fold数
    count=$(ls -1 $RESULTS_DIR/*.pth 2>/dev/null | wc -l)
    if [ $count -gt 0 ]; then
        echo -n " [$count/5 folds完成]"
    fi
done

echo
echo "=================================="
echo "训练已完成！"
echo "=================================="
echo

# 显示最终日志
echo "最终日志:"
echo "---------"
tail -50 $LOG_FILE
echo

# 显示所有保存的模型
echo "保存的模型文件:"
echo "---------------"
ls -lh $RESULTS_DIR/*.pth 2>/dev/null

# 如果有summary文件，显示摘要
if [ -f "$RESULTS_DIR/training_summary.pkl" ]; then
    echo
    echo "训练摘要已保存: $RESULTS_DIR/training_summary.pkl"
    echo
    echo "使用以下命令查看详细结果:"
    echo "python3 -c \"import pickle; s=pickle.load(open('$RESULTS_DIR/training_summary.pkl','rb')); print('平均Spearman:', s['mean_spearman']); print('各Fold:', s['fold_spearman'])\""
fi
