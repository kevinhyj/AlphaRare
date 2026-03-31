"""
计算多层ESM2实验的统计信息
"""
import json
import numpy as np
from pathlib import Path

# 读取所有种子的结果
multilayer_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/multi_seed/multilayer_topk8_mix')
single_layer_dir = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/multi_seed/single_layer_topk8')

seeds = [42, 123, 456, 789, 2023, 2024, 2025, 3407]

print("=" * 80)
print("多层ESM2 + Scalar Mix + Top-K=8 + 注意力池化")
print("=" * 80)

multilayer_rhos = []
for seed in seeds:
    file_path = multilayer_dir / f'seed_{seed}.json'
    if file_path.exists():
        with open(file_path) as f:
            data = json.load(f)
            mean_rho = data['mean_rho']
            multilayer_rhos.append(mean_rho)
            print(f"Seed {seed}: {mean_rho:.4f}")
    else:
        print(f"Seed {seed}: 文件不存在")

if multilayer_rhos:
    print(f"\n8种子平均: {np.mean(multilayer_rhos):.4f} ± {np.std(multilayer_rhos):.4f}")

print("\n" + "=" * 80)
print("单层ESM2 (layer 32) + Top-K=8 + 注意力池化")
print("=" * 80)

single_layer_rhos = []
for seed in seeds:
    file_path = single_layer_dir / f'seed_{seed}.json'
    if file_path.exists():
        with open(file_path) as f:
            data = json.load(f)
            mean_rho = data['mean_rho']
            single_layer_rhos.append(mean_rho)
            print(f"Seed {seed}: {mean_rho:.4f}")
    else:
        print(f"Seed {seed}: 文件不存在")

if single_layer_rhos:
    print(f"\n8种子平均: {np.mean(single_layer_rhos):.4f} ± {np.std(single_layer_rhos):.4f}")

print("\n" + "=" * 80)
print("对比")
print("=" * 80)
print(f"单层ESM2: {np.mean(single_layer_rhos):.4f} ± {np.std(single_layer_rhos):.4f}")
print(f"多层ESM2: {np.mean(multilayer_rhos):.4f} ± {np.std(multilayer_rhos):.4f}")
print(f"差异: {np.mean(multilayer_rhos) - np.mean(single_layer_rhos):.4f}")
