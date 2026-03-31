#!/bin/bash
#
# with_receptor 实验完整流程
#
# 用法:
#   bash run_with_receptor_pipeline.sh [step]
#
# Steps:
#   1 - 仅准备数据
#   2 - 仅运行训练 (需要先运行step 1)
#   3 - 仅分析结果 (需要先运行step 2)
#   all - 运行全部流程 (默认)
#

set -e  # 遇到错误立即退出

STEP=${1:-all}

echo "=================================================="
echo "with_receptor 实验流程"
echo "=================================================="
echo "Step: $STEP"
echo ""

# 进入正确的目录
cd /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN

# ========== Step 1: 数据准备 ==========
if [[ "$STEP" == "1" || "$STEP" == "all" ]]; then
    echo ""
    echo "=================================================="
    echo "Step 1: 准备数据"
    echo "=================================================="
    echo ""

    python3 prepare_with_receptor_data.py

    echo ""
    echo "✓ 数据准备完成!"
    echo ""
fi

# ========== Step 2: 运行训练 ==========
if [[ "$STEP" == "2" || "$STEP" == "all" ]]; then
    echo ""
    echo "=================================================="
    echo "Step 2: 并行训练 (9个实验)"
    echo "=================================================="
    echo ""

    # 检查数据文件是否存在
    if [[ ! -f "data/with_receptor_esm2_only_topk8.pkl" ]]; then
        echo "错误: 数据文件不存在!"
        echo "请先运行: bash run_with_receptor_pipeline.sh 1"
        exit 1
    fi

    python3 run_all_with_receptor_experiments.py

    echo ""
    echo "✓ 训练启动完成!"
    echo ""
    echo "监控训练进度:"
    echo "  tail -f logs/with_receptor_parallel/*.log"
    echo ""
    echo "检查GPU占用:"
    echo "  watch -n 1 nvidia-smi"
    echo ""

    # 如果是all模式，等待训练完成
    if [[ "$STEP" == "all" ]]; then
        echo "等待所有实验完成..."
        echo "(按 Ctrl+C 可以中断等待，训练会继续在后台运行)"
        echo ""

        # 等待所有训练进程完成
        while pgrep -f "train_with_receptor_5fold.py" > /dev/null; do
            running=$(pgrep -f "train_with_receptor_5fold.py" | wc -l)
            echo -ne "\r运行中的实验: $running/9 "
            sleep 10
        done

        echo ""
        echo ""
        echo "✓ 所有实验完成!"
        echo ""
    fi
fi

# ========== Step 3: 分析结果 ==========
if [[ "$STEP" == "3" || "$STEP" == "all" ]]; then
    echo ""
    echo "=================================================="
    echo "Step 3: 分析结果"
    echo "=================================================="
    echo ""

    # 检查是否有结果文件
    result_count=$(find results/with_receptor_*_seed* -name "summary.pkl" 2>/dev/null | wc -l)

    if [[ $result_count -eq 0 ]]; then
        echo "错误: 未找到任何结果文件!"
        echo "请先运行训练: bash run_with_receptor_pipeline.sh 2"
        exit 1
    fi

    echo "找到 $result_count 个实验结果"
    echo ""

    python3 analyze_with_receptor_results.py

    echo ""
    echo "✓ 结果分析完成!"
    echo ""
    echo "查看结果:"
    echo "  cat results/with_receptor_analysis/all_results.csv"
    echo "  cat results/with_receptor_analysis/variant_comparison.csv"
    echo ""
fi

# ========== 完成 ==========
if [[ "$STEP" == "all" ]]; then
    echo ""
    echo "=================================================="
    echo "实验流程完成!"
    echo "=================================================="
    echo ""
    echo "结果位置:"
    echo "  - 训练结果: results/with_receptor_*_seed*/"
    echo "  - 分析结果: results/with_receptor_analysis/"
    echo "  - 训练日志: logs/with_receptor_parallel/"
    echo ""
    echo "下一步:"
    echo "  1. 查看分析结果: cat results/with_receptor_analysis/all_results.csv"
    echo "  2. 对比 monomer vs with_receptor"
    echo "  3. 使用最佳模型预测候选序列"
    echo ""
fi
