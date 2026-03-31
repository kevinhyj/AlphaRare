# ESM2 序列提取指南

## 关键配置

| 项目 | 配置 |
|------|------|
| **环境** | `esm_project` (Python 3.9) |
| **工作目录** | `/data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/CHD_experiment/` |
| **关键依赖** | fair-esm, attrs, einops |
| **模型** | `esm2_t33_650M_UR50D` (650M参数) |

## 环境安装

```bash
# 激活环境
conda activate esm_project

# 安装依赖（必须使用官方PyPI源，清华源会403错误）
pip install fair-esm attrs einops -i https://pypi.org/simple
```

## 代码配置

```python
# 1. 添加路径（必须）
import sys
sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro')

# 2. 导入ESM
import esm

# 3. 加载模型
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model.eval()
model = model.to(device)

# 4. 提取embeddings
batch_converter = alphabet.get_batch_converter()
data = [("protein", sequence)]
batch_labels, batch_strs, batch_tokens = batch_converter(data)
batch_tokens = batch_tokens.to(device)

with torch.no_grad():
    results = model(batch_tokens, repr_layers=[32], return_contacts=False)

# 提取layer 32（去掉BOS/EOS token）
emb = results["representations"][32][0, 1:-1, :].cpu().numpy()  # (seq_len, 1280)
```

## 常见错误及解决

### 1. ModuleNotFoundError: No module named 'esm'
```bash
pip install fair-esm -i https://pypi.org/simple
```

### 2. ModuleNotFoundError: No module named 'attr'
```bash
pip install attrs
```

### 3. ModuleNotFoundError: No module named 'einops'
```bash
pip install einops
```

### 4. HTTP error 403 from pypi.tuna.tsinghua.edu.cn
**问题**: 清华源不允许下载fair-esm
**解决**: 使用官方PyPI源
```bash
pip install fair-esm -i https://pypi.org/simple
```

### 5. TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'
**问题**: Python版本太低（<3.10），不支持新语法
**解决**: 使用Python 3.9的esm_project环境，或升级到Python 3.10+

## 使用示例

### 单GPU提取
```bash
conda activate esm_project
python scripts/extract_chd_candidates_esm2.py --gpu 0 --start_idx 0 --end_idx 10000
```

### 6个GPU并行提取（推荐）
```bash
# 43,244个序列，分配到6个GPU
conda activate esm_project

# GPU 0: 0-7207
python scripts/extract_chd_candidates_esm2.py --gpu 0 --start_idx 0 --end_idx 7207 > /tmp/extract_esm2_gpu0.log 2>&1 &

# GPU 1: 7207-14414
python scripts/extract_chd_candidates_esm2.py --gpu 1 --start_idx 7207 --end_idx 14414 > /tmp/extract_esm2_gpu1.log 2>&1 &

# GPU 2: 14414-21622
python scripts/extract_chd_candidates_esm2.py --gpu 2 --start_idx 14414 --end_idx 21622 > /tmp/extract_esm2_gpu2.log 2>&1 &

# GPU 3: 21622-28830
python scripts/extract_chd_candidates_esm2.py --gpu 3 --start_idx 21622 --end_idx 28830 > /tmp/extract_esm2_gpu3.log 2>&1 &

# GPU 4: 28830-36040
python scripts/extract_chd_candidates_esm2.py --gpu 4 --start_idx 28830 --end_idx 36040 > /tmp/extract_esm2_gpu4.log 2>&1 &

# GPU 5: 36040-43244
python scripts/extract_chd_candidates_esm2.py --gpu 5 --start_idx 36040 --end_idx 43244 > /tmp/extract_esm2_gpu5.log 2>&1 &
```

### 监控进度
```bash
# 查看已提取数量
ls /data3/CHD_candidates_esm2/*.npz | wc -l

# 查看单个GPU日志
tail -f /tmp/extract_esm2_gpu0.log

# 查看所有GPU状态
ps aux | grep extract_chd_candidates_esm2 | grep -v grep

# 检查GPU使用
nvidia-smi
```

## 性能指标

| 指标 | 数值 |
|------|------|
| 单GPU速度 | ~17 seq/s |
| 6GPU并行速度 | ~102 seq/s |
| 43,244序列总耗时 | ~25-30分钟 |
| 单个NPZ文件大小 | ~100-200 KB |
| 总输出大小 | ~4-8 GB |

## 输出格式

```python
# 每个序列保存为一个NPZ文件
# 文件名: {mutation_id}.npz
# 例如: rank00001_chd_binder_4006_1_PHE17.npz

import numpy as np
data = np.load('/data3/CHD_candidates_esm2/rank00001_chd_binder_4006_1_PHE17.npz')
emb = data['representations']  # Shape: (seq_len, 1280)
```

## 关键文件

| 文件 | 说明 |
|------|------|
| `scripts/extract_chd_candidates_esm2.py` | 候选序列提取脚本 |
| `scripts/extract_chd_esm2.py` | 训练样本提取脚本（参考） |
| `CHD_interface_mutations_parallel.csv` | 输入：43,244个候选序列 |
| `/data3/CHD_candidates_esm2/` | 输出：NPZ格式embeddings |

## 注意事项

1. **不要用evolvepro路径**：虽然代码里 `sys.path.insert(0, '/data4/huangyanjie/NCAA/EvolvePro')`，但实际用的是fair-esm包，不是evolvepro/plm/esm/下的extract.py

2. **必须从官方PyPI安装**：清华源对fair-esm有403限制

3. **环境选择**：必须用esm_project (Python 3.9)，其他环境可能有兼容性问题

4. **输出路径**：数据保存到/data3而非/data4，因为data4空间不足

5. **断点续传**：脚本会自动跳过已存在的NPZ文件

## 历史记录

- **2026-01-09**: 成功用6个GPU并行提取43,244个CHD候选序列
- **关键依赖**: fair-esm 2.0.0, attrs, einops
- **环境**: esm_project (Python 3.9.23)
