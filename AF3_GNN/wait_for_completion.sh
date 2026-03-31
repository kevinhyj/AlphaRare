#!/bin/bash

cd /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN

while true; do
    COUNT=`ls results/multi_seed/multilayer_topk8_mix/*.json 2>/dev/null | wc -l`
    echo "[`date '+%H:%M:%S'`] 完成: $COUNT/8"

    if [ $COUNT -eq 8 ]; then
        echo "所有训练完成！"
        echo ""

        # 汇总结果
        source /data4/huangyanjie/miniconda3/etc/profile.d/conda.sh
        conda activate dl_hw1

        python3 << 'EOF'
import json
import numpy as np

seeds = [42, 123, 456, 789, 2023, 2024, 2025, 3407]
base_path = 'results/multi_seed/multilayer_topk8_mix'

print('='*60)
print('多层ESM2 + Top-K=8 最终结果')
print('='*60)
print()

results = []
for seed in seeds:
    file_path = f'{base_path}/seed_{seed}.json'
    with open(file_path, 'r') as f:
        data = json.load(f)
        results.append((seed, data['mean_rho'], data['within_seed_std'], data['fold_rhos']))
        print(f'Seed {seed:5d}: {data["mean_rho"]:.3f} ± {data["within_seed_std"]:.3f}')

mean_rhos = [r[1] for r in results]
overall_mean = np.mean(mean_rhos)
overall_std = np.std(mean_rhos)

print()
print('='*60)
print(f'8种子总体平均: {overall_mean:.3f} ± {overall_std:.3f}')
print('='*60)
EOF
        break
    fi

    sleep 120
done
