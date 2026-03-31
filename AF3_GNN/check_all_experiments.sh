#!/bin/bash
# 监控所有配置的多随机种子实验进度

echo "========================================"
echo "多随机种子实验总进度 - $(date '+%H:%M:%S')"
echo "========================================"
echo ""

# 所有配置
CONFIGS=("single_layer_topk12" "single_layer_topk8" "single_layer_topk16" "multilayer_topk12_mix")

total_completed=0
total_expected=$((${#CONFIGS[@]} * 8))

for config in "${CONFIGS[@]}"; do
    config_dir="results/multi_seed/${config}"

    if [ "$config" = "single_layer_topk12" ]; then
        # 第一个实验使用seeds目录
        config_dir="results/multi_seed/seeds"
    fi

    if [ -d "$config_dir" ]; then
        completed=$(ls -1 "$config_dir"/*.json 2>/dev/null | wc -l)
        total_completed=$((total_completed + completed))

        if [ $completed -gt 0 ]; then
            echo "[$config] 完成: $completed/8"

            # 显示已完成种子的结果
            for json_file in "$config_dir"/*.json; do
                if [ -f "$json_file" ]; then
                    seed=$(basename "$json_file" | sed 's/seed_//;s/.json//')
                    mean_rho=$(python3 -c "import json; print(f\"{json.load(open('$json_file'))['mean_rho']:.4f}\")" 2>/dev/null)
                    if [ ! -z "$mean_rho" ]; then
                        echo "  种子 $seed: Rho = $mean_rho"
                    fi
                fi
            done
        else
            # 检查是否有日志文件（已启动）
            if [ -f "$config_dir/gpu0_seed42.log" ]; then
                echo "[$config] 运行中: 0/8 完成"
            else
                echo "[$config] 未启动"
            fi
        fi
    else
        echo "[$config] 未启动"
    fi
    echo ""
done

echo "========================================"
echo "总进度: $total_completed / $total_expected"
echo "========================================"
