"""
准备+NTD_FL数据集
将现有的multilayer_topk8_graph.pkl中的label替换为+NTD_FL值
"""

import pickle
import pandas as pd
import os

def prepare_ntdfl_data():
    # 读取活性数据
    activity_df = pd.read_csv('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/NTD_activity.csv')
    print(f"读取活性数据: {len(activity_df)}个样本")

    # 创建Name到+NTD_FL的映射
    ntdfl_dict = dict(zip(activity_df['Name'], activity_df['+NTD_FL']))

    # 读取现有的图数据
    input_path = '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/multilayer_topk8_graph.pkl'
    with open(input_path, 'rb') as f:
        graph_data = pickle.load(f)

    print(f"读取图数据: {len(graph_data)}个样本")

    # 替换label为+NTD_FL
    updated_count = 0
    for item in graph_data:
        name = item['name']
        if name in ntdfl_dict:
            old_label = item['label']
            new_label = ntdfl_dict[name]
            item['label'] = new_label
            updated_count += 1
            if updated_count <= 3:
                print(f"  {name}: {old_label:.4f} (sensing_fold) -> {new_label:.2f} (+NTD_FL)")

    print(f"\n成功更新 {updated_count}/{len(graph_data)} 个样本的标签")

    # 保存新数据
    output_path = '/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/data/multilayer_topk8_ntdfl_graph.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(graph_data, f)

    print(f"\n新数据已保存到: {output_path}")

    # 验证
    with open(output_path, 'rb') as f:
        verify_data = pickle.load(f)

    labels = [item['label'] for item in verify_data]
    print(f"\n验证新数据:")
    print(f"  样本数: {len(verify_data)}")
    print(f"  +NTD_FL范围: [{min(labels):.2f}, {max(labels):.2f}]")
    print(f"  +NTD_FL均值: {sum(labels)/len(labels):.2f}")

    return output_path

if __name__ == '__main__':
    prepare_ntdfl_data()
