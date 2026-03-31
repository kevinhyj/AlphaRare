"""
创建单层+NTD_FL数据
"""

import pickle
import pandas as pd

# 读取活性数据
activity_df = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/NTD_activity.csv')
ntdfl_dict = dict(zip(activity_df['Name'], activity_df['+NTD_FL']))

# 读取single layer图数据
with open('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_graph.pkl', 'rb') as f:
    graph_data = pickle.load(f)

print(f"读取single layer图数据: {len(graph_data)}个样本")
print(f"第一个样本的node_features维度: {graph_data[0]['node_features'].shape}")

# 替换label为+NTD_FL
updated_count = 0
for item in graph_data:
    name = item['name']
    if name in ntdfl_dict:
        old_label = item['label']
        new_label = ntdfl_dict[name]
        item['label'] = new_label
        updated_count += 1

print(f"\n成功更新 {updated_count}/{len(graph_data)} 个样本的标签")

# 保存新数据
output_path = '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/single_layer_topk8_ntdfl_graph.pkl'
with open(output_path, 'wb') as f:
    pickle.dump(graph_data, f)

print(f"\n新数据已保存到: {output_path}")

# 验证
labels = [item['label'] for item in graph_data]
print(f"\n验证新数据:")
print(f"  样本数: {len(graph_data)}")
print(f"  +NTD_FL范围: [{min(labels):.0f}, {max(labels):.0f}]")
print(f"  node_features维度: {graph_data[0]['node_features'].shape}")
