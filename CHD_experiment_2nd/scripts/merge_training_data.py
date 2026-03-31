"""
合并CHD训练数据
1. 原始20个样本 (CHD_binder_sensing_folds.csv)
2. 新11个样本 (CHD_FL_2nd结果汇总_right.xlsx → CHD_interface_mutations_parallel.csv 匹配序列)
合并为统一的训练CSV
"""

import pandas as pd
from pathlib import Path

# === 路径配置 ===
SCRIPT_DIR = Path(__file__).parent
BASE_DIR = SCRIPT_DIR.parent
DATA_DIR = BASE_DIR / 'data'
DATA_DIR.mkdir(exist_ok=True)

OLD_CSV = BASE_DIR / '../CHD_experiment/CHD_binder_sensing_folds.csv'
NEW_XLSX = BASE_DIR / '../CHD_experiment/CHD_FL_2nd结果汇总_right.xlsx'
PARALLEL_CSV = BASE_DIR / '../CHD_experiment/CHD_interface_mutations_parallel.csv'

# === 3字母AA映射 ===
AA_MAP = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}


def main():
    print("=" * 80)
    print("合并 CHD 训练数据")
    print("=" * 80)

    # === 1. 加载原始20个样本 ===
    df_old = pd.read_csv(OLD_CSV)
    # 标准化列名
    df_old.columns = df_old.columns.str.strip()
    # 找到sensing folds列
    sf_col = [c for c in df_old.columns if 'sensing' in c.lower()][0]
    df_old = df_old.rename(columns={
        'name': 'name',
        'sequence': 'sequence',
        sf_col: 'sensing_folds'
    })
    df_old['source'] = 'original_20'
    print(f"\n[1] 原始样本: {len(df_old)} 个")

    # === 2. 加载11个新样本 ===
    df_new = pd.read_excel(NEW_XLSX)
    df_new.columns = df_new.columns.str.strip()
    # 清理列名
    col_map = {}
    for c in df_new.columns:
        if 'Unnamed' in str(c):
            continue
        if '-CHD FL' in c and 'average' not in c and 'avg' not in c.lower():
            col_map[c] = '-CHD FL'
        elif '+CHD FL' in c and 'average' not in c and 'avg' not in c.lower():
            col_map[c] = '+CHD FL'
        elif 'sensing' in c.lower():
            col_map[c] = 'sensing_folds'
    df_new = df_new.rename(columns=col_map)

    print(f"\n[2] 新样本(xlsx): {len(df_new)} 个")
    print(f"  列名: {list(df_new.columns)}")

    # === 3. 解析新样本的mutation_id ===
    # xlsx name格式: '2192-Asp84' -> binder_id='2192', mut='Asp84'
    df_new['binder_id'] = df_new.iloc[:, 0].str.split('-').str[0].str.lstrip('0')
    df_new['mut_short'] = df_new.iloc[:, 0].str.split('-').str[1]
    df_new['orig_res_3'] = df_new['mut_short'].str.extract(r'([A-Za-z]+)(\d+)')[0].str.upper()
    df_new['pos'] = df_new['mut_short'].str.extract(r'([A-Za-z]+)(\d+)')[1]
    df_new['orig_res_1'] = df_new['orig_res_3'].map(AA_MAP)

    print(f"\n[3] 解析新样本:")
    print(df_new[['binder_id', 'orig_res_3', 'orig_res_1', 'pos']].to_string())

    # === 4. 加载parallel CSV并匹配 ===
    df_parallel = pd.read_csv(PARALLEL_CSV)
    parts = df_parallel['mutation_id'].str.extract(r'rank\d+_chd_binder_(\d+)_(\d+)_(.+)$')
    df_parallel['binder_id'] = parts[0]
    df_parallel['repeat'] = parts[1]
    df_parallel['rest'] = parts[2]
    res_pos = df_parallel['rest'].str.extract(r'([A-Z]+)(\d+)')
    df_parallel['orig_res_3'] = res_pos[0]
    df_parallel['pos'] = res_pos[1]
    df_parallel['orig_res_1'] = df_parallel['orig_res_3'].map(AA_MAP)

    print(f"\n[4] Parallel CSV加载完成: {len(df_parallel)} 条记录")

    # === 5. 匹配 ===
    matched = []
    failed = []

    for _, row in df_new.iterrows():
        bid = str(int(row['binder_id']))
        pos = str(int(row['pos']))
        res = row['orig_res_1']

        mask = (df_parallel['binder_id'] == bid) & \
               (df_parallel['pos'] == pos) & \
               (df_parallel['orig_res_1'] == res)
        hits = df_parallel[mask]

        if len(hits) == 1:
            hit = hits.iloc[0]
            matched.append({
                'name': hit['mutation_id'],
                'sequence': hit['mutated_sequence'],
                'sensing_folds': row['sensing_folds'],
                'source': 'new_2nd_round'
            })
        else:
            failed.append({
                'xlsx_name': row.iloc[0],
                'binder_id': bid,
                'pos': pos,
                'res': res,
                'reason': f"{len(hits)} hits" if len(hits) > 1 else "NOT FOUND"
            })

    print(f"\n[5] 匹配结果:")
    print(f"  成功: {len(matched)} / {len(df_new)}")
    print(f"  失败: {len(failed)}")
    for f in failed:
        print(f"    - {f['xlsx_name']} (bid={f['binder_id']}, pos={f['pos']}, res={f['res']}): {f['reason']}")

    df_matched = pd.DataFrame(matched)
    print(f"\n[6] 匹配上的新样本:")
    print(df_matched[['name', 'sensing_folds']].to_string())

    # === 6. 合并 ===
    df_merged = pd.concat([
        df_old[['name', 'sequence', 'sensing_folds', 'source']],
        df_matched[['name', 'sequence', 'sensing_folds', 'source']]
    ], ignore_index=True)

    # 检查重复
    dup = df_merged[df_merged['name'].duplicated(keep=False)]
    if len(dup) > 0:
        print(f"\n[WARNING] 发现重复样本: {len(dup)}")
        print(dup[['name', 'source']].to_string())
        df_merged = df_merged.drop_duplicates(subset='name', keep='first')

    print(f"\n[7] 合并完成:")
    print(f"  总样本: {len(df_merged)}")
    print(f"  原始: {len(df_merged[df_merged['source'] == 'original_20'])}")
    print(f"  新增: {len(df_merged[df_merged['source'] == 'new_2nd_round'])}")

    # === 7. 保存 ===
    output_file = DATA_DIR / 'CHD_training_merged.csv'
    df_merged[['name', 'sequence', 'sensing_folds']].to_csv(output_file, index=False)
    print(f"\n[8] 保存到: {output_file}")

    print("\n" + "=" * 80)
    print("完成!")
    print("=" * 80)


if __name__ == '__main__':
    main()
