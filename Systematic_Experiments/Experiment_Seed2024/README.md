# 实验 2: Random Seed = 2024

## 配置参数

```python
random_seed = 2024  # 从42改为2024
n_splits = 5  # 5折交叉验证
shuffle = True
```

## 实验日期
2025-11-10 (第二次运行)

## 结果摘要

| 排名 | 特征 | 模型 | 验证集Spearman |
|------|------|------|---------------|
| 1 | ESM2_Single | NN | +0.338 |
| 2 | ESM2_Single | RF | +0.090 |
| 3 | AF3_Single | NN | +0.086 |

完整结果见 `all_results_summary_seed2024.csv`
