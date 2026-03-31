#!/usr/bin/env python3
"""检查训练集36个分子的预测值范围"""

import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN')

import numpy as np
import pandas as pd
import torch
import pickle
from pathlib import Path
from gnn_models import AF3_GNN

# 加载训练数据
data_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/graph_info.csv')
graph_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl')
model_path = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/results/multimodal/ESM2_AF3Pair_GNN_fold1_best.pth')

# 读取标签
df = pd.read_csv(data_file)
print(f"训练集标签范围: {df['label'].min():.4f} - {df['label'].max():.4f}")
print(f"训练集标签均值: {df['label'].mean():.4f}")
print(f"训练集标签标准差: {df['label'].std():.4f}")
print()

# 加载图数据
with open(graph_file, 'rb') as f:
    graphs = pickle.load(f)

print(f"图数据数量: {len(graphs)}")
print()

# 加载模型
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = AF3_GNN(
    node_dim=1280,
    edge_dim=128,
    hidden_dim=256,
    num_gnn_layers=2,
    dropout=0.4,
    mlp_dims=[128, 64]
)
checkpoint = torch.load(model_path, map_location=device, weights_only=False)
model.load_state_dict(checkpoint)
model = model.to(device)
model.eval()

print("对36个训练样本进行预测...")

# 预测所有训练样本
predictions = []
labels = []
names = []

for graph in graphs:
    node_features = torch.FloatTensor(graph['node_features']).unsqueeze(0).to(device)
    edge_features = torch.FloatTensor(graph['edge_features']).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(node_features, edge_features).cpu().item()

    predictions.append(pred)
    labels.append(graph['label'])
    names.append(graph['name'])

predictions = np.array(predictions)
labels = np.array(labels)

print(f"\n预测值范围: {predictions.min():.4f} - {predictions.max():.4f}")
print(f"预测值均值: {predictions.mean():.4f}")
print(f"预测值标准差: {predictions.std():.4f}")
print()

print(f"真实标签范围: {labels.min():.4f} - {labels.max():.4f}")
print(f"真实标签均值: {labels.mean():.4f}")
print(f"真实标签标准差: {labels.std():.4f}")
print()

# 显示一些样本
print("前10个样本:")
print(f"{'名称':<40} {'真实值':>10} {'预测值':>10} {'差异':>10}")
print("="*72)
for i in range(10):
    diff = predictions[i] - labels[i]
    print(f"{names[i]:<40} {labels[i]:>10.4f} {predictions[i]:>10.4f} {diff:>10.4f}")

print("\n高活性样本 (label > 3.0):")
high_activity_idx = labels > 3.0
if high_activity_idx.sum() > 0:
    print(f"{'名称':<40} {'真实值':>10} {'预测值':>10} {'差异':>10}")
    print("="*72)
    for i in np.where(high_activity_idx)[0]:
        diff = predictions[i] - labels[i]
        print(f"{names[i]:<40} {labels[i]:>10.4f} {predictions[i]:>10.4f} {diff:>10.4f}")
