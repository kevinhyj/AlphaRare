"""
从multimodal_multiseed结果中提取统计信息
"""
import json
import numpy as np

with open('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/multimodal_multiseed/multiseed_results.json') as f:
    data = json.load(f)

seeds = data['seeds']
print(f"种子: {seeds}\n")

for method_name in ['AF3_Single', 'ESM2', 'Combined']:
    print(f"{'='*60}")
    print(f"{method_name}")
    print(f"{'='*60}")

    method_results = data['results'][method_name]

    print(f"| 种子 | Mean Rho | Std |")
    print(f"|------|----------|-----|")

    all_mean_rhos = []
    all_stds = []

    for i, seed in enumerate(seeds):
        result = method_results[i]
        mean_rho = result['val_mean']
        std = result['val_std']

        all_mean_rhos.append(mean_rho)
        all_stds.append(std)

        print(f"| {seed} | {mean_rho:.3f} | {std:.3f} |")

    overall_mean = np.mean(all_mean_rhos)
    overall_std = np.std(all_mean_rhos)

    print(f"| **均值** | **{overall_mean:.3f} ± {overall_std:.3f}** | - |")
    print()
