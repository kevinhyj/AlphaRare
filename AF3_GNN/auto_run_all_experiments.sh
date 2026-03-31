#!/bin/bash
# 自动运行所有Top-4模型的实验并生成最终报告
# 完全自动化，无需人工干预

LOG_FILE="results/multi_seed/auto_experiments.log"
mkdir -p results/multi_seed

echo "========================================"  | tee -a "$LOG_FILE"
echo "自动化实验启动 - $(date)"  | tee -a "$LOG_FILE"
echo "========================================"  | tee -a "$LOG_FILE"
echo ""  | tee -a "$LOG_FILE"

# 配置信息
declare -A CONFIGS
CONFIGS["single_layer_topk8"]="data/single_layer_topk8_graph.pkl false"
CONFIGS["single_layer_topk16"]="data/single_layer_topk16_graph.pkl false"
CONFIGS["multilayer_topk12_mix"]="data/multilayer_topk12_graph.pkl true"

CONFIG_ORDER=("single_layer_topk8" "single_layer_topk16" "multilayer_topk12_mix")

# 运行每个配置
for config in "${CONFIG_ORDER[@]}"; do
    IFS=' ' read -r data_file use_scalar_mix <<< "${CONFIGS[$config]}"

    echo "========================================" | tee -a "$LOG_FILE"
    echo "配置: $config - $(date)" | tee -a "$LOG_FILE"
    echo "========================================"  | tee -a "$LOG_FILE"
    echo ""  | tee -a "$LOG_FILE"

    # 检查数据文件
    if [ ! -f "$data_file" ]; then
        echo "错误: 数据文件不存在: $data_file" | tee -a "$LOG_FILE"
        continue
    fi

    # 等待前一个配置完成
    echo "等待前一批实验完成..." | tee -a "$LOG_FILE"
    while [ $(ps aux | grep "run_single_seed.py" | grep -v grep | wc -l) -gt 0 ]; do
        completed=$(ls -1 results/multi_seed/${config}/*.json 2>/dev/null | wc -l || echo 0)
        echo "  当前配置进度: $completed/8 - $(date '+%H:%M:%S')" | tee -a "$LOG_FILE"
        sleep 60
    done
    echo "前一批实验已完成！" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"

    # 启动当前配置
    echo "启动 $config 实验..." | tee -a "$LOG_FILE"
    bash launch_config_experiment.sh "$config" "$data_file" "$use_scalar_mix" >> "$LOG_FILE" 2>&1

    echo "配置 $config 已启动" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"
    sleep 10
done

# 等待最后一批实验完成
echo "========================================" | tee -a "$LOG_FILE"
echo "等待最后一批实验完成... - $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

while [ $(ps aux | grep "run_single_seed.py" | grep -v grep | wc -l) -gt 0 ]; do
    # 显示所有配置的进度
    echo "" | tee -a "$LOG_FILE"
    echo "实验进度汇总 - $(date '+%H:%M:%S'):" | tee -a "$LOG_FILE"

    for config in "${CONFIG_ORDER[@]}"; do
        completed=$(ls -1 results/multi_seed/${config}/*.json 2>/dev/null | wc -l || echo 0)
        echo "  [$config] $completed/8" | tee -a "$LOG_FILE"
    done

    sleep 120  # 每2分钟检查一次
done

echo "" | tee -a "$LOG_FILE"
echo "所有实验已完成！" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# 生成最终报告
echo "========================================" | tee -a "$LOG_FILE"
echo "生成性能评估报告 - $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

python summarize_top4_results.py | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "✅ 所有任务完成！ - $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "结果文件:" | tee -a "$LOG_FILE"
echo "  - 汇总报告: results/multi_seed/top4_summary.json" | tee -a "$LOG_FILE"
echo "  - 完整日志: results/multi_seed/auto_experiments.log" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# 发送完成信号
touch results/multi_seed/EXPERIMENTS_COMPLETED
echo "完成标记已创建: results/multi_seed/EXPERIMENTS_COMPLETED" | tee -a "$LOG_FILE"
