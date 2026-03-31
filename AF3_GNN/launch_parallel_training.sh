#!/bin/bash
# 在8个GPU上并行启动8个随机种子训练

# 清理旧结果
rm -rf results/multi_seed/seeds
mkdir -p results/multi_seed/seeds

# 8个随机种子
SEEDS=(42 123 456 789 2023 2024 2025 3407)

# 在每个GPU上启动一个种子
for i in {0..7}; do
    GPU_ID=$i
    SEED=${SEEDS[$i]}
    LOG_FILE="results/multi_seed/seeds/gpu${GPU_ID}_seed${SEED}.log"

    echo "启动 GPU ${GPU_ID}, 种子 ${SEED}"
    CUDA_VISIBLE_DEVICES=$GPU_ID python -u run_single_seed.py \
        --gpu 0 \
        --seed $SEED \
        --data data/single_layer_topk12_graph.pkl \
        --output_dir results/multi_seed/seeds \
        > "$LOG_FILE" 2>&1 &

    sleep 1
done

echo ""
echo "所有8个训练任务已启动！"
echo "监控进度："
echo "  watch -n 10 'ls -1 results/multi_seed/seeds/*.json 2>/dev/null | wc -l'"
echo "查看日志："
echo "  tail -f results/multi_seed/seeds/gpu0_seed42.log"
