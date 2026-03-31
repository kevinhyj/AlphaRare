#!/bin/bash
# 监控实验进度，完成后自动运行性能评估

LOG_FILE="results/multi_seed/auto_evaluation.log"

echo "========================================"  | tee "$LOG_FILE"
echo "自动评估监控启动 - $(date)"  | tee -a "$LOG_FILE"
echo "========================================"  | tee -a "$LOG_FILE"
echo ""  | tee -a "$LOG_FILE"

# 等待所有8个种子训练进程结束
echo "等待所有实验完成..." | tee -a "$LOG_FILE"
echo "预计完成时间: 约2-3小时" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# 持续监控
last_check_time=$(date +%s)
while true; do
    current_time=$(date +%s)
    running_processes=$(ps aux | grep "run_single_seed.py" | grep -v grep | wc -l)

    # 每10分钟报告一次进度
    if [ $((current_time - last_check_time)) -ge 600 ]; then
        echo "进度更新 - $(date '+%Y-%m-%d %H:%M:%S'):" | tee -a "$LOG_FILE"
        echo "  运行中的进程: $running_processes" | tee -a "$LOG_FILE"

        # 检查每个配置的完成情况
        for config in single_layer_topk8 single_layer_topk16 multilayer_topk12_mix; do
            if [ -d "results/multi_seed/${config}" ]; then
                completed=$(ls -1 results/multi_seed/${config}/*.json 2>/dev/null | wc -l || echo 0)
                echo "  [$config] $completed/8 完成" | tee -a "$LOG_FILE"
            fi
        done
        echo "" | tee -a "$LOG_FILE"

        last_check_time=$current_time
    fi

    # 检查是否所有进程都结束
    if [ $running_processes -eq 0 ]; then
        # 再等待30秒确保文件都写入完成
        sleep 30

        # 再次确认
        if [ $(ps aux | grep "run_single_seed.py" | grep -v grep | wc -l) -eq 0 ]; then
            break
        fi
    fi

    sleep 60  # 每分钟检查一次
done

echo "========================================" | tee -a "$LOG_FILE"
echo "所有实验已完成！- $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# 等待额外30秒确保所有文件写入
sleep 30

# 运行性能评估
echo "开始生成性能评估报告..." | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

python summarize_top4_results.py 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "✅ 所有任务完成！- $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# 创建完成标记
touch results/multi_seed/ALL_EXPERIMENTS_COMPLETED
echo "完成标记已创建: results/multi_seed/ALL_EXPERIMENTS_COMPLETED" | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "📊 查看结果:" | tee -a "$LOG_FILE"
echo "  - 汇总报告: results/multi_seed/top4_summary.json" | tee -a "$LOG_FILE"
echo "  - 评估日志: results/multi_seed/auto_evaluation.log" | tee -a "$LOG_FILE"
echo "  - 实验日志: results/multi_seed/top4_experiments.log" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
