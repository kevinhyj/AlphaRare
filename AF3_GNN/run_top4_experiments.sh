#!/bin/bash
# 为排名前四（除了正在运行的topk12）的其他三个模型运行8随机种子实验

echo "========================================"
echo "Top-4 模型多随机种子评测"
echo "========================================"
echo ""

# 配置信息
declare -A CONFIGS
CONFIGS=(
    ["single_layer_topk8"]="data/single_layer_topk8_graph.pkl false"
    ["single_layer_topk16"]="data/single_layer_topk16_graph.pkl false"
    ["multilayer_topk12_mix"]="data/multilayer_topk12_graph.pkl true"
)

# 运行顺序
CONFIG_ORDER=("single_layer_topk8" "single_layer_topk16" "multilayer_topk12_mix")

for config in "${CONFIG_ORDER[@]}"; do
    IFS=' ' read -r data_file use_scalar_mix <<< "${CONFIGS[$config]}"

    echo "========================================"
    echo "配置: $config"
    echo "数据: $data_file"
    echo "Scalar Mix: $use_scalar_mix"
    echo "========================================"
    echo ""

    # 检查数据文件是否存在
    if [ ! -f "$data_file" ]; then
        echo "错误: 数据文件不存在: $data_file"
        echo "跳过此配置..."
        echo ""
        continue
    fi

    # 等待前一个配置完成（检查是否有run_single_seed.py进程在运行）
    echo "等待前一批实验完成..."
    while [ $(ps aux | grep "run_single_seed.py" | grep -v grep | wc -l) -gt 0 ]; do
        sleep 30
    done
    echo "前一批实验已完成！"
    echo ""

    # 启动当前配置的实验
    chmod +x launch_config_experiment.sh
    ./launch_config_experiment.sh "$config" "$data_file" "$use_scalar_mix"

    echo ""
    echo "配置 $config 已启动，等待5秒后继续..."
    sleep 5
    echo ""
done

echo "========================================"
echo "所有配置已启动！"
echo "========================================"
echo ""
echo "监控所有实验进度："
echo "  watch -n 30 './check_all_experiments.sh'"
