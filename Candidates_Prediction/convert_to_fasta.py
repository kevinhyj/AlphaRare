"""
将候选序列CSV转换为FASTA格式
"""
import pandas as pd
from pathlib import Path

# 读取CSV
csv_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/SARS-COV2-NTD_binder_all_10874seqs.csv')
fasta_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/Candidates_Prediction/candidates_10874.fasta')

df = pd.read_csv(csv_file)
print(f"读取 {len(df)} 个序列")

# 写入FASTA格式
with open(fasta_file, 'w') as f:
    for idx, row in df.iterrows():
        mutation_id = row['mutation_id']
        sequence = row['mutated_sequence']
        f.write(f">{mutation_id}\n")
        f.write(f"{sequence}\n")

print(f"FASTA文件已保存: {fasta_file}")
print(f"总共 {len(df)} 个序列")
