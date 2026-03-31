#!/bin/bash

# 多层ESM2 + Top-K=8 并行训练启动脚本
# 8个种子在8个GPU上并行运行

# 激活conda环境
source /data4/huangyanjie/miniconda3/etc/profile.d/conda.sh
conda activate dl_hw1

DATA_PATH="data/multilayer_topk8_graph.pkl"
OUTPUT_DIR="results/multi_seed/multilayer_topk8_mix"
LOG_DIR="logs/multilayer_topk8"

# 确保目录存在
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

# 8个种子和对应的GPU
SEEDS=(42 123 456 789 2023 2024 2025 3407)
GPUS=(0 1 2 3 4 5 6 7)

echo "================================================"
echo "启动多层ESM2 + Top-K=8 并行训练"
echo "8个种子 × 8个GPU"
echo "Python环境: $(which python)"
echo "================================================"
echo ""

# 启动所有训练进程
for i in {0..7}; do
    SEED=${SEEDS[$i]}
    GPU=${GPUS[$i]}
    LOG_FILE="${LOG_DIR}/seed_${SEED}_gpu${GPU}.log"

    echo "启动 Seed=$SEED 在 GPU=$GPU"
    echo "  日志文件: $LOG_FILE"

    nohup python -u train_multilayer_topk8_single_seed.py \
        --data_path $DATA_PATH \
        --seed $SEED \
        --gpu $GPU \
        --output_dir $OUTPUT_DIR \
        > $LOG_FILE 2>&1 &

    echo "  进程ID: $!"
    echo ""
done

echo "================================================"
echo "所有训练进程已启动！"
echo "================================================"
echo ""
echo "监控命令:"
echo "  查看所有进程: ps aux | grep train_multilayer_topk8_single_seed"
echo "  查看日志: tail -f logs/multilayer_topk8/seed_42_gpu0.log"
echo "  查看GPU使用: nvidia-smi"
echo ""
