#!/bin/bash
# 监控优化实验进度

echo "======================================================================"
echo "GNN优化实验进度监控"
echo "======================================================================"
echo ""

RESULTS_DIR="/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/optimized_experiments"

# 实验列表
experiments=(
    "single_layer_full"
    "multilayer_full_no_mix"
    "multilayer_full_with_mix"
    "single_layer_topk8"
    "single_layer_topk12"
    "single_layer_topk16"
    "single_layer_topk24"
    "multilayer_topk8_mix"
    "multilayer_topk12_mix"
    "multilayer_topk16_mix"
    "multilayer_topk24_mix"
)

exp_names=(
    "单层ESM2 + 完整图"
    "多层ESM2 + 完整图（无ScalarMix）"
    "多层ESM2 + 完整图（ScalarMix）"
    "单层ESM2 + TopK=8"
    "单层ESM2 + TopK=12"
    "单层ESM2 + TopK=16"
    "单层ESM2 + TopK=24"
    "多层ESM2 + ScalarMix + TopK=8"
    "多层ESM2 + ScalarMix + TopK=12"
    "多层ESM2 + ScalarMix + TopK=16"
    "多层ESM2 + ScalarMix + TopK=24"
)

for i in "${!experiments[@]}"; do
    exp="${experiments[$i]}"
    exp_name="${exp_names[$i]}"
    exp_dir="$RESULTS_DIR/$exp"

    if [ -d "$exp_dir" ]; then
        # 统计已完成的fold数（有results.json的算完成）
        if [ -f "$exp_dir/results.json" ]; then
            status="✓ 完成"
            # 读取结果
            mean_rho=$(python3 -c "import json; data=json.load(open('$exp_dir/results.json')); print(f\"{data['mean_val_rho']:.4f}\")" 2>/dev/null)
            if [ -n "$mean_rho" ]; then
                status="✓ 完成 (Rho: $mean_rho)"
            fi
        else
            # 统计有多少fold的模型
            num_models=$(ls "$exp_dir"/fold*_best.pth 2>/dev/null | wc -l)
            if [ "$num_models" -gt 0 ]; then
                status="⏳ 训练中 ($num_models/5 folds)"
            else
                status="⏸ 未开始"
            fi
        fi
    else
        status="⏸ 未开始"
    fi

    printf "[%2d] %-45s %s\n" "$((i+1))" "$exp_name" "$status"
done

echo ""
echo "----------------------------------------------------------------------"
echo "进程状态:"
if pgrep -f "train_optimized_gnn.py" > /dev/null; then
    echo "✓ 训练进程正在运行"

    # GPU使用情况
    echo ""
    echo "GPU使用情况:"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | awk '{printf "  GPU %s: %3s%% 利用率, %5s/%5s MB 内存\n", $1, $2, $3, $4}'
else
    echo "✗ 训练进程未运行"
fi

echo ""
echo "======================================================================"
echo "使用方法:"
echo "  watch -n 10 bash monitor_experiments.sh  # 每10秒自动刷新"
echo "======================================================================"
