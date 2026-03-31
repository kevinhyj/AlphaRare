# af3_single_only (with_receptor) - Best Model

## 性能
- **单种子性能**: 0.6810 ± 0.1611
- **3种子平均**: 0.5095 ± 0.1995

## 配置
- **节点特征**: AF3 single (384D, with_receptor)
- **边特征**: AF3 pair (128D, with_receptor)
- **图结构**: Top-K=8
- **随机种子**: 456

## 5折结果
| Fold | Val Rho |
|------|---------|
| 1 | 0.7619 |
| 2 | 0.4286 |
| 3 | 0.7143 |
| 4 | 0.6429 |
| 5 | 0.8571 |

## 文件
- `fold1-5_best.pth`: 5折最佳模型
- `training.log`: 完整训练日志
- `fold_results.csv`: 5折结果汇总

## 来源
`AF3_GNN/results/with_receptor_af3_single_only_seed456/`
