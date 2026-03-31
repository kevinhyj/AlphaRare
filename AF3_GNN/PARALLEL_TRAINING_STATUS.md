# GPU并行训练状态

## 🚀 训练已启动

**启动时间**: 2024-11-14 15:05
**训练模式**: 3个配置在3个GPU上并行训练
**预计完成时间**: 1.5-2小时后 (约16:30-17:00)

## 📊 配置信息

| 配置 | MSE权重 | Ranking权重 | GPU | 输出目录 |
|------|---------|-------------|-----|----------|
| Config 1 | 0.4 | 0.6 | GPU 0 | `results/seed42_hybrid_mse4rank6_topk8/` |
| Config 2 | 0.5 | 0.5 | GPU 1 | `results/seed42_hybrid_mse5rank5_topk8/` |
| Config 3 | 0.6 | 0.4 | GPU 2 | `results/seed42_hybrid_mse6rank4_topk8/` |

## 🎯 预期结果

基于之前的训练经验:

### Config 1 (MSE 0.4 + Ranking 0.6)
- **预期Spearman**: 0.48-0.52
- **预测范围**: 2.0-3.0 (扩大60-90倍)
- **特点**: 更注重排序，预测范围大

### Config 2 (MSE 0.5 + Ranking 0.5) ⭐ 最平衡
- **预期Spearman**: 0.55-0.60
- **预测范围**: 1.5-2.5 (扩大45-75倍)
- **特点**: 平衡数值准确性和排序正确性

### Config 3 (MSE 0.6 + Ranking 0.4)
- **预期Spearman**: 0.58-0.62
- **预测范围**: 1.0-2.0 (扩大30-60倍)
- **特点**: 更注重数值准确性，最稳定

## 🔍 监控方法

### 方法1: 查看日志
```bash
tail -f /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/train_parallel_configs.log
```

**注意**: 由于多进程输出缓冲，日志可能会延迟更新。这是正常现象。

### 方法2: 监控脚本
```bash
bash /data4/huangyanjie/NCAA/EvolvePro/NTD_experiment/AF3_GNN/monitor_parallel.sh
```

### 方法3: 检查进程
```bash
ps aux | grep train_parallel_configs.py
```

### 方法4: 查看GPU使用
```bash
nvidia-smi
```
应该看到GPU 0, 1, 2有负载。

### 方法5: 检查模型文件
```bash
ls -lh results/seed42_hybrid_mse*/
```
训练过程中会生成模型文件。

## ⏰ 时间估算

- **每个Fold**: 15-25分钟
- **每个配置**: 5 folds × 20分钟 = 100分钟
- **并行总时长**: ~100分钟 (因为三个配置同时运行)
- **预计完成**: 约16:45

## 📁 输出文件

训练完成后，每个配置会生成:

```
results/seed42_hybrid_mse{X}rank{Y}_topk8/
├── fold1_best.pth
├── fold2_best.pth  
├── fold3_best.pth
├── fold4_best.pth
├── fold5_best.pth
└── training_summary.pkl
```

## 🎓 技术说明

### 为什么使用多进程?

1. **GPU资源充分利用**: 有8个A100 GPU，只用1个太浪费
2. **并行加速**: 3个配置同时训练，总时间不变
3. **快速对比**: 一次运行得到3组结果，快速找到最佳配置

### 多进程输出缓冲

Python多进程的print输出可能会被缓冲，不会实时写入日志文件。这是正常现象，不影响训练。

**解决方案**: 训练完成后，所有输出会一次性写入日志。

或者可以检查:
- GPU使用情况 (nvidia-smi)
- 进程状态 (ps aux)
- 模型文件生成情况 (ls results/)

## ✅ 训练完成标志

训练完成后，日志会显示:

```
所有配置训练完成!
总耗时: XX.X 分钟

结果对比
配置      MSE权重    Rank权重   Spearman       预测范围
--------------------------------------------------------------
Config 1  0.4        0.6        X.XXXX±X.XXXX  X.XXX
Config 2  0.5        0.5        X.XXXX±X.XXXX  X.XXX
Config 3  0.6        0.4        X.XXXX±X.XXXX  X.XXX

最佳配置: Config X
```

## 🐛 故障排查

### 如果长时间没有日志输出

1. **检查进程是否在运行**:
   ```bash
   ps aux | grep train_parallel_configs.py
   ```

2. **检查GPU是否有负载**:
   ```bash
   nvidia-smi
   ```
   应该看到GPU 0, 1, 2的GPU-Util >0%

3. **检查是否有错误**:
   ```bash
   grep -i "error\|exception\|traceback" train_parallel_configs.log
   ```

4. **等待更长时间**: 初始化可能需要1-2分钟

### 如果进程终止了

查看日志末尾:
```bash
tail -100 train_parallel_configs.log
```

---

**状态**: 🟢 训练中
**最后更新**: 2024-11-14 15:07
**下次检查**: 15:30 (25分钟后应该有进展)
