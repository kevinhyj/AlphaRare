"""
提取CHD候选序列的ESM2 layer 32 per-residue embeddings

输入: CHD_interface_mutations_parallel.csv (43,244 sequences)
输出: /data3/CHD_candidates_esm2/ (NPZ格式)

==============================================================================
重要: ESM2提取正确用法
==============================================================================

1. 环境配置:
   - 环境名: esm_project (Python 3.9)
   - 关键依赖:
     * fair-esm (需要从官方PyPI安装，清华源403错误)
     * attrs, einops (fair-esm依赖)

   安装命令:
   conda activate esm_project
   pip install fair-esm attrs einops -i https://pypi.org/simple

2. 路径配置:
   - sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro')
   - import esm (从evolvepro包中导入，但实际使用fair-esm)
   - 模型: esm.pretrained.esm2_t33_650M_UR50D()

3. 常见问题:
   Q: ModuleNotFoundError: No module named 'esm'
   A: 需要安装fair-esm: pip install fair-esm -i https://pypi.org/simple

   Q: ModuleNotFoundError: No module named 'attr'
   A: pip install attrs

   Q: ModuleNotFoundError: No module named 'einops'
   A: pip install einops

   Q: HTTP error 403 from pypi.tuna.tsinghua.edu.cn
   A: 使用官方源: pip install fair-esm -i https://pypi.org/simple

4. 性能:
   - 单GPU速度: ~17 seq/s
   - 6个GPU并行: 43,244序列约30分钟

==============================================================================
用法示例:
==============================================================================

# 单GPU提取
conda activate esm_project
python scripts/extract_chd_candidates_esm2.py --gpu 0 --start_idx 0 --end_idx 10000

# 6个GPU并行提取全部序列
for gpu in 0 1 2 3 4 5; do
    case $gpu in
        0) range="0 7207" ;;
        1) range="7207 14414" ;;
        2) range="14414 21622" ;;
        3) range="21622 28830" ;;
        4) range="28830 36040" ;;
        5) range="36040 43244" ;;
    esac
    python scripts/extract_chd_candidates_esm2.py --gpu $gpu --start_idx ${range%% *} --end_idx ${range##* } > /tmp/extract_esm2_gpu${gpu}.log 2>&1 &
done

# 检查进度
ls /data3/CHD_candidates_esm2/*.npz | wc -l
tail -f /tmp/extract_esm2_gpu0.log

==============================================================================
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import sys
import argparse
import time

# 添加路径 - 与extract_chd_esm2.py相同
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro')

try:
    import esm
except ImportError:
    print("请安装 fair-esm: pip install fair-esm")
    sys.exit(1)


def extract_esm2_layer32(model, alphabet, sequence, device='cuda'):
    """
    提取ESM2 layer 32的per-residue embeddings

    Args:
        model: ESM2模型
        alphabet: ESM2 alphabet
        sequence: 蛋白质序列
        device: 设备

    Returns:
        emb: (seq_len, 1280) per-residue embeddings
    """
    # 准备输入 - fair-esm 2.0 API
    batch_converter = alphabet.get_batch_converter()
    data = [("protein", sequence)]
    batch_labels, batch_strs, batch_tokens = batch_converter(data)

    # 移动到GPU
    if device.startswith('cuda') and torch.cuda.is_available():
        batch_tokens = batch_tokens.to(device)

    # 前向传播，提取layer 32
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[32], return_contacts=False)

    # 提取layer 32的表示（去掉BOS/EOS token）
    # results["representations"][32]: (batch=1, seq_len+2, 1280)
    emb = results["representations"][32][0, 1:-1, :].cpu().numpy()

    return emb


def main():
    parser = argparse.ArgumentParser(description='提取CHD候选序列ESM2 embeddings')
    parser.add_argument('--gpu', type=int, default=0, help='GPU编号')
    parser.add_argument('--start_idx', type=int, default=0, help='起始索引（用于并行）')
    parser.add_argument('--end_idx', type=int, default=None, help='结束索引（用于并行）')

    args = parser.parse_args()

    # 配置
    input_file = Path('/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/CHD_interface_mutations_parallel.csv')
    output_dir = Path('/data3/CHD_candidates_esm2')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("提取CHD候选序列 ESM2 Layer 32 Per-Residue Embeddings")
    print("="*80)
    print(f"输入文件: {input_file}")
    print(f"输出目录: {output_dir}")
    print(f"GPU: {args.gpu}")
    print("="*80)

    # 加载模型 - 使用fair-esm 2.0 API
    print("\n加载 ESM2 模型 (esm2_t33_650M_UR50D)...")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        model = model.to(device)
        print(f"使用设备: {device} - {torch.cuda.get_device_name(args.gpu)}")
    else:
        print(f"使用 CPU")

    # 读取序列
    print("\n读取候选序列...")
    df = pd.read_csv(input_file)

    # 选择处理范围
    if args.end_idx is not None:
        df = df.iloc[args.start_idx:args.end_idx]
        print(f"处理范围: [{args.start_idx}, {args.end_idx})")
    else:
        df = df.iloc[args.start_idx:]
        print(f"处理范围: [{args.start_idx}, {len(df)+args.start_idx})")

    total_seqs = len(df)
    print(f"待处理序列数: {total_seqs}")

    # 处理每个序列
    success_count = 0
    failed_samples = []
    skipped_count = 0

    start_time = time.time()

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="提取ESM2 embeddings", unit="seq"):
        mutation_id = row['mutation_id']
        sequence = row['mutated_sequence']

        # 检查是否已存在
        output_file = output_dir / f"{mutation_id}.npz"
        if output_file.exists():
            skipped_count += 1
            continue

        try:
            # 提取embeddings
            emb = extract_esm2_layer32(model, alphabet, sequence, device=device)

            # 保存为NPZ文件
            np.savez_compressed(output_file, representations=emb)

            success_count += 1

        except Exception as e:
            tqdm.write(f"\n错误: {mutation_id}: {e}")
            failed_samples.append(mutation_id)
            continue

    elapsed_time = time.time() - start_time

    print(f"\n" + "="*80)
    print(f"完成!")
    print(f"成功提取: {success_count}/{total_seqs}")
    print(f"跳过(已存在): {skipped_count}")
    if failed_samples:
        print(f"失败样本 ({len(failed_samples)}): {failed_samples[:10]}...")
    print(f"耗时: {elapsed_time:.2f} 秒 ({elapsed_time/60:.2f} 分钟)")
    if success_count > 0:
        print(f"平均速度: {success_count/elapsed_time:.2f} seq/s")
    print(f"保存目录: {output_dir}")
    print("="*80)


if __name__ == '__main__':
    main()
