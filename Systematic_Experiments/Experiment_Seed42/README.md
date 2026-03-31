# 实验 1: Random Seed = 42

## 配置参数

```python
random_seed = 42
n_splits = 5  # 5折交叉验证
shuffle = True
```

## 实验日期
2025-11-10 (第一次运行)

## 结果摘要

| 排名 | 特征 | 模型 | 验证集Spearman |
|------|------|------|---------------|
| 1 | ESM2_Single | NN | +0.262 |
| 2 | ESM2_Single | RF | +0.143 |
| 3 | AF3_ESM2_Single | NN | +0.045 |

完整结果见 `all_results_summary.csv`
