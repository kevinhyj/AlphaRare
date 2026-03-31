# esm2_af3_combined (with_receptor)

## 性能
- **单种子性能**: 0.5786 ± 0.2992
- **3种子平均**: 0.4952 ± 0.0743

## 配置
- **节点特征**: ESM2 + AF3 single (1664D)
- **边特征**: AF3 pair (128D, with_receptor)
- **图结构**: Top-K=8
- **随机种子**: 42

## 5折结果
| Fold | Val Rho |
|------|---------|
| 1 | 0.5000 |
| 2 | 0.7500 |
| 3 | 0.7857 |
| 4 | 0.1429 |
| 5 | 0.6071 |

## 文件
- `fold1-5_best.pth`: 5折最佳模型
- `training.log`: 完整训练日志
- `fold_results.csv`: 5折结果汇总

## 来源
`AF3_GNN/results/with_receptor_esm2_af3_combined_seed42/`
