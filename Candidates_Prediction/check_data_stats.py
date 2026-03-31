"""
检查训练数据的标签分布
"""
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pickle
from pathlib import Path

data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl')
with open(data_file, 'rb') as f:
    data = pickle.load(f)

labels = [item['label'] for item in data]

print("="*50)
print("训练数据标签统计")
print("="*50)
print(f"样本数: {len(labels)}")
print(f"最小值: {min(labels):.4f}")
print(f"最大值: {max(labels):.4f}")
print(f"均值: {np.mean(labels):.4f}")
print(f"中位数: {np.median(labels):.4f}")
print(f"标准差: {np.std(labels):.4f}")
print()
print("分位数:")
for q in [0.25, 0.5, 0.75]:
    print(f"  {q*100}%: {np.quantile(labels, q):.4f}")
