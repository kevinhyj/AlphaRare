#!/bin/bash
# 为指定配置启动8个随机种子的并行实验

if [ $# -lt 3 ]; then
    echo "用法: $0 <config_name> <data_file> <use_scalar_mix>"
    echo "示例: $0 single_layer_topk8 data/single_layer_topk8_graph.pkl false"
    exit 1
fi

CONFIG_NAME=$1
DATA_FILE=$2
USE_SCALAR_MIX=$3

# 创建输出目录
OUTPUT_DIR="results/multi_seed/${CONFIG_NAME}"
mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "启动配置: $CONFIG_NAME"
echo "数据文件: $DATA_FILE"
echo "Scalar Mix: $USE_SCALAR_MIX"
echo "输出目录: $OUTPUT_DIR"
echo "========================================"

# 8个随机种子
SEEDS=(42 123 456 789 2023 2024 2025 3407)

# 在每个GPU上启动一个种子
for i in {0..7}; do
    GPU_ID=$i
    SEED=${SEEDS[$i]}
    LOG_FILE="${OUTPUT_DIR}/gpu${GPU_ID}_seed${SEED}.log"

    echo "启动 GPU ${GPU_ID}, 种子 ${SEED}"

    # 根据use_scalar_mix决定传递参数
    if [ "$USE_SCALAR_MIX" = "true" ]; then
        CUDA_VISIBLE_DEVICES=$GPU_ID python -u run_single_seed.py \
            --gpu 0 \
            --seed $SEED \
            --data "$DATA_FILE" \
            --output_dir "$OUTPUT_DIR" \
            --use_scalar_mix \
            > "$LOG_FILE" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES=$GPU_ID python -u run_single_seed.py \
            --gpu 0 \
            --seed $SEED \
            --data "$DATA_FILE" \
            --output_dir "$OUTPUT_DIR" \
            > "$LOG_FILE" 2>&1 &
    fi

    sleep 1
done

echo ""
echo "所有8个训练任务已启动！"
echo "监控进度："
echo "  ls -1 ${OUTPUT_DIR}/*.json 2>/dev/null | wc -l"
echo "查看日志："
echo "  tail -f ${OUTPUT_DIR}/gpu0_seed42.log"
