#!/usr/bin/env python3
"""
训练序列模型：BiGRU和TCN，使用5-fold交叉验证
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from scipy.stats import spearmanr, pearsonr
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

from models import BiGRUModel, TCNModel, count_parameters

# 随机种子
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class SequenceDataset(Dataset):
    """序列级数据集"""
    def __init__(self, embeddings, lengths, labels):
        """
        Args:
            embeddings: (N, seq_len, 1280)
            lengths: (N,)
            labels: (N,)
        """
        self.embeddings = torch.FloatTensor(embeddings)
        self.lengths = torch.LongTensor(lengths)
        self.labels = torch.FloatTensor(labels).unsqueeze(1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.lengths[idx], self.labels[idx]


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    predictions = []
    targets = []

    for x, lengths, y in dataloader:
        x = x.to(device)
        lengths = lengths.to(device)
        y = y.to(device)

        # 前向传播
        optimizer.zero_grad()
        output = model(x, lengths)
        loss = criterion(output, y)

        # 反向传播
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        predictions.append(output.detach().cpu().numpy())
        targets.append(y.cpu().numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    avg_loss = total_loss / len(targets)
    spearman = spearmanr(predictions, targets)[0]
    pearson = pearsonr(predictions.flatten(), targets.flatten())[0]

    return avg_loss, spearman, pearson


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for x, lengths, y in dataloader:
            x = x.to(device)
            lengths = lengths.to(device)
            y = y.to(device)

            output = model(x, lengths)
            loss = criterion(output, y)

            total_loss += loss.item() * len(y)
            predictions.append(output.cpu().numpy())
            targets.append(y.cpu().numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    avg_loss = total_loss / len(targets)
    spearman = spearmanr(predictions, targets)[0]
    pearson = pearsonr(predictions.flatten(), targets.flatten())[0]

    return avg_loss, spearman, pearson, predictions


def train_with_cv(model_class, model_name, embeddings, lengths, labels,
                  model_params, n_splits=5, n_epochs=200, batch_size=8,
                  learning_rate=0.001, weight_decay=1e-4, patience=30,
                  output_dir='.'):
    """
    使用交叉验证训练模型

    Args:
        model_class: 模型类 (BiGRUModel 或 TCNModel)
        model_name: 模型名称
        embeddings: (N, seq_len, 1280)
        lengths: (N,)
        labels: (N,)
        model_params: 模型参数字典
        n_splits: 交叉验证折数
        n_epochs: 最大训练轮数
        batch_size: 批大小
        learning_rate: 学习率
        weight_decay: L2正则化系数
        patience: 早停耐心值
        output_dir: 输出目录
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # 交叉验证
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    fold_results = []
    all_train_metrics = []
    all_val_metrics = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(embeddings)):
        print(f"\n{'='*70}")
        print(f"Fold {fold + 1}/{n_splits}")
        print(f"{'='*70}")

        # 准备数据
        train_dataset = SequenceDataset(
            embeddings[train_idx],
            lengths[train_idx],
            labels[train_idx]
        )
        val_dataset = SequenceDataset(
            embeddings[val_idx],
            lengths[val_idx],
            labels[val_idx]
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 创建模型
        model = model_class(**model_params).to(device)

        if fold == 0:
            print(f"\n模型参数量: {count_parameters(model):,}")

        # 优化器和损失函数
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        # 训练
        best_val_spearman = -np.inf
        best_epoch = 0
        patience_counter = 0

        train_losses = []
        train_spearmans = []
        val_losses = []
        val_spearmans = []

        for epoch in range(n_epochs):
            # 训练
            train_loss, train_spearman, train_pearson = train_epoch(
                model, train_loader, criterion, optimizer, device
            )

            # 验证
            val_loss, val_spearman, val_pearson, _ = evaluate(
                model, val_loader, criterion, device
            )

            train_losses.append(train_loss)
            train_spearmans.append(train_spearman)
            val_losses.append(val_loss)
            val_spearmans.append(val_spearman)

            # 早停
            if val_spearman > best_val_spearman:
                best_val_spearman = val_spearman
                best_epoch = epoch
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(), output_dir / f'{model_name}_fold{fold+1}_best.pth')
            else:
                patience_counter += 1

            if (epoch + 1) % 20 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f}, Spearman: {train_spearman:.3f} | "
                      f"Val Loss: {val_loss:.4f}, Spearman: {val_spearman:.3f}")

            if patience_counter >= patience:
                print(f"\n早停于 epoch {epoch+1} (最佳: epoch {best_epoch+1})")
                break

        # 加载最佳模型并评估
        model.load_state_dict(torch.load(output_dir / f'{model_name}_fold{fold+1}_best.pth'))
        train_loss, train_spearman, train_pearson, train_preds = evaluate(
            model, train_loader, criterion, device
        )
        val_loss, val_spearman, val_pearson, val_preds = evaluate(
            model, val_loader, criterion, device
        )

        print(f"\nFold {fold+1} 最终结果:")
        print(f"  训练集 - Spearman: {train_spearman:.3f}, Pearson: {train_pearson:.3f}")
        print(f"  验证集 - Spearman: {val_spearman:.3f}, Pearson: {val_pearson:.3f}")

        fold_results.append({
            'fold': fold + 1,
            'train_spearman': train_spearman,
            'train_pearson': train_pearson,
            'val_spearman': val_spearman,
            'val_pearson': val_pearson,
            'best_epoch': best_epoch + 1
        })

        all_train_metrics.append({
            'losses': train_losses,
            'spearmans': train_spearmans
        })
        all_val_metrics.append({
            'losses': val_losses,
            'spearmans': val_spearmans
        })

    # 汇总结果
    print(f"\n{'='*70}")
    print(f"{model_name} - 交叉验证汇总")
    print(f"{'='*70}")

    train_spearmans = [r['train_spearman'] for r in fold_results]
    val_spearmans = [r['val_spearman'] for r in fold_results]

    print(f"训练集 Spearman: {np.mean(train_spearmans):.3f} ± {np.std(train_spearmans):.3f}")
    print(f"验证集 Spearman: {np.mean(val_spearmans):.3f} ± {np.std(val_spearmans):.3f}")

    # 保存结果
    results = {
        'model_name': model_name,
        'model_params': model_params,
        'training_params': {
            'n_epochs': n_epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'weight_decay': weight_decay,
            'patience': patience
        },
        'fold_results': fold_results,
        'summary': {
            'train_mean': float(np.mean(train_spearmans)),
            'train_std': float(np.std(train_spearmans)),
            'val_mean': float(np.mean(val_spearmans)),
            'val_std': float(np.std(val_spearmans))
        }
    }

    with open(output_dir / f'{model_name}_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # 绘制学习曲线
    plot_learning_curves(all_train_metrics, all_val_metrics, model_name, output_dir)

    return results


def plot_learning_curves(train_metrics, val_metrics, model_name, output_dir):
    """绘制学习曲线"""
    n_folds = len(train_metrics)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss曲线
    for i in range(n_folds):
        axes[0].plot(train_metrics[i]['losses'], alpha=0.3, color='blue')
        axes[0].plot(val_metrics[i]['losses'], alpha=0.3, color='orange')

    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{model_name} - Loss')
    axes[0].legend(['Train', 'Val'])
    axes[0].grid(True, alpha=0.3)

    # Spearman曲线
    for i in range(n_folds):
        axes[1].plot(train_metrics[i]['spearmans'], alpha=0.3, color='blue')
        axes[1].plot(val_metrics[i]['spearmans'], alpha=0.3, color='orange')

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Spearman Correlation')
    axes[1].set_title(f'{model_name} - Spearman')
    axes[1].legend(['Train', 'Val'])
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'{model_name}_learning_curves.png', dpi=150)
    plt.close()


def main():
    print("=" * 70)
    print("训练序列模型：BiGRU 和 TCN")
    print("=" * 70)

    # 加载数据
    print("\n=== 加载数据 ===")
    features_dir = Path('features')

    embeddings = np.load(features_dir / 'esm2_sequence_embeddings.npy')
    lengths = np.load(features_dir / 'sequence_lengths.npy')
    seq_info = pd.read_csv(features_dir / 'sequence_info.csv')

    # 加载活性标签
    activity_df = pd.read_csv('../combined_AF3_ESM2/NTD_activity.csv')

    # 合并数据
    merged_df = seq_info.merge(activity_df, left_on='name', right_on='Name', how='inner')

    print(f"数据形状:")
    print(f"  Embeddings: {embeddings.shape}")
    print(f"  Lengths: {lengths.shape}")
    print(f"  Labels: {merged_df.shape[0]} samples")

    labels = merged_df['sensing_fold'].values

    # 输出目录
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)

    # ========== BiGRU模型 ==========
    print("\n" + "=" * 70)
    print("训练 BiGRU 模型")
    print("=" * 70)

    bigru_params = {
        'input_dim': 1280,
        'hidden_dim': 128,
        'num_layers': 1,
        'dropout': 0.4,
        'mlp_dims': [64]
    }

    bigru_results = train_with_cv(
        model_class=BiGRUModel,
        model_name='BiGRU_Attention',
        embeddings=embeddings,
        lengths=lengths,
        labels=labels,
        model_params=bigru_params,
        n_splits=5,
        n_epochs=200,
        batch_size=8,
        learning_rate=0.001,
        weight_decay=1e-4,
        patience=30,
        output_dir=output_dir
    )

    # ========== TCN模型 ==========
    print("\n" + "=" * 70)
    print("训练 TCN 模型")
    print("=" * 70)

    tcn_params = {
        'input_dim': 1280,
        'hidden_dim': 128,
        'num_channels': [128, 128],
        'kernel_size': 3,
        'dropout': 0.4,
        'mlp_dims': [64]
    }

    tcn_results = train_with_cv(
        model_class=TCNModel,
        model_name='TCN_Attention',
        embeddings=embeddings,
        lengths=lengths,
        labels=labels,
        model_params=tcn_params,
        n_splits=5,
        n_epochs=200,
        batch_size=8,
        learning_rate=0.001,
        weight_decay=1e-4,
        patience=30,
        output_dir=output_dir
    )

    # ========== 对比结果 ==========
    print("\n" + "=" * 70)
    print("模型对比")
    print("=" * 70)

    comparison = pd.DataFrame([
        {
            'Model': 'BiGRU + Attention',
            'Train Spearman': f"{bigru_results['summary']['train_mean']:.3f} ± {bigru_results['summary']['train_std']:.3f}",
            'Val Spearman': f"{bigru_results['summary']['val_mean']:.3f} ± {bigru_results['summary']['val_std']:.3f}"
        },
        {
            'Model': 'TCN + Attention',
            'Train Spearman': f"{tcn_results['summary']['train_mean']:.3f} ± {tcn_results['summary']['train_std']:.3f}",
            'Val Spearman': f"{tcn_results['summary']['val_mean']:.3f} ± {tcn_results['summary']['val_std']:.3f}"
        }
    ])

    print(comparison.to_string(index=False))

    comparison.to_csv(output_dir / 'model_comparison.csv', index=False)

    print("\n" + "=" * 70)
    print("训练完成！")
    print(f"结果已保存到 {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
