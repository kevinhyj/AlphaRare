#!/usr/bin/env python3
"""运行所有系统化实验：特征类型 × 模型类型 (Random Seed = 2024)"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.optim as optim
import json
import warnings
warnings.filterwarnings('ignore')

# ===== 修改随机种子 =====
RANDOM_SEED = 2024  # 从42改为2024
# =========================

# 设置所有随机种子
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)


class NeuralNetwork(nn.Module):
    """简单的神经网络"""
    def __init__(self, input_dim, hidden_dims=[256, 128, 64]):
        super(NeuralNetwork, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def train_nn(X_train, y_train, X_val, y_val, input_dim, epochs=200):
    """训练神经网络"""
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1)

    model = NeuralNetwork(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 30:
            break

    model.load_state_dict(best_model_state)
    return model


def train_rf(X_train, y_train):
    """训练随机森林"""
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        min_samples_split=3,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,  # 使用新的随机种子
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate_model(model, X, y, model_type='nn'):
    """评估模型"""
    if model_type == 'nn':
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            predictions = model(X_tensor).numpy().flatten()
    else:  # rf
        predictions = model.predict(X)

    spearman_corr, _ = spearmanr(y, predictions)
    r2 = r2_score(y, predictions)
    mae = mean_absolute_error(y, predictions)

    return {'Spearman': spearman_corr, 'R2': r2, 'MAE': mae}, predictions


def cross_validate(X, y, model_type='nn', n_splits=5):
    """5折交叉验证"""
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)  # 使用新的随机种子

    train_spearmans = []
    val_spearmans = []

    for train_idx, val_idx in kfold.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        if model_type == 'nn':
            model = train_nn(X_train, y_train, X_val, y_val, X.shape[1])
        else:  # rf
            model = train_rf(X_train, y_train)

        train_metrics, _ = evaluate_model(model, X_train, y_train, model_type)
        val_metrics, _ = evaluate_model(model, X_val, y_val, model_type)

        train_spearmans.append(train_metrics['Spearman'])
        val_spearmans.append(val_metrics['Spearman'])

    return {
        'train_mean': np.mean(train_spearmans),
        'train_std': np.std(train_spearmans),
        'val_mean': np.mean(val_spearmans),
        'val_std': np.std(val_spearmans)
    }


def run_experiment(feature_file, feature_name, model_type, output_dir):
    """运行单个实验"""
    print(f"\n{'='*70}")
    print(f"实验: {feature_name} + {model_type.upper()}")
    print(f"{'='*70}")

    # 加载数据
    features_dir = Path('features')
    X = pd.read_csv(features_dir / feature_file, index_col=0).values
    y = pd.read_csv(features_dir / 'activity.csv', index_col=0)['sensing_fold'].values

    print(f"特征维度: {X.shape}")

    # 交叉验证
    results = cross_validate(X, y, model_type, n_splits=5)

    print(f"训练集 Spearman: {results['train_mean']:.3f} ± {results['train_std']:.3f}")
    print(f"验证集 Spearman: {results['val_mean']:.3f} ± {results['val_std']:.3f}")

    # 保存结果
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results['feature_name'] = feature_name
    results['model_type'] = model_type
    results['input_dim'] = X.shape[1]
    results['random_seed'] = RANDOM_SEED  # 记录随机种子

    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results


def main():
    print("=" * 70)
    print(f"系统化实验：所有特征 × 所有模型 (Random Seed = {RANDOM_SEED})")
    print("=" * 70)

    # 实验配置
    experiments = [
        # AF3 Features
        ('af3_single.csv', 'AF3_Single', 'AF3_Features/single'),
        ('af3_pair.csv', 'AF3_Pair', 'AF3_Features/pair'),
        ('af3_combined.csv', 'AF3_Combined', 'AF3_Features/combined'),

        # ESM2 Features
        ('esm2_single.csv', 'ESM2_Single', 'ESM2_Features/single'),

        # AF3+ESM2 Features
        ('af3_esm2_single.csv', 'AF3_ESM2_Single', 'AF3_ESM2_Features/single'),
        ('af3_esm2_combined.csv', 'AF3_ESM2_Combined', 'AF3_ESM2_Features/combined'),
    ]

    all_results = []

    # 运行所有实验
    for feature_file, feature_name, base_path in experiments:
        for model_type in ['nn', 'rf']:
            output_dir = Path(base_path) / model_type.upper()

            try:
                results = run_experiment(feature_file, feature_name, model_type, output_dir)
                all_results.append(results)
            except Exception as e:
                print(f"错误: {e}")
                continue

    # 汇总结果
    print("\n" + "=" * 70)
    print("所有实验结果汇总")
    print("=" * 70)

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values('val_mean', ascending=False)

    print(f"\n{'':<25} {'模型':<5} {'输入维度':<8} {'验证集Spearman':<20}")
    print("-" * 70)
    for _, row in results_df.iterrows():
        print(f"{row['feature_name']:<25} {row['model_type'].upper():<5} "
              f"{row['input_dim']:<8} {row['val_mean']:>6.3f} ± {row['val_std']:<6.3f}")

    # 保存汇总
    results_df.to_csv('all_results_summary_seed2024.csv', index=False)
    print(f"\n汇总结果已保存: all_results_summary_seed2024.csv")

    # 绘制对比图
    plot_results(results_df)

    print("\n" + "=" * 70)
    print("所有实验完成！")
    print("=" * 70)


def plot_results(results_df):
    """绘制结果对比图"""
    fig, ax = plt.subplots(figsize=(14, 6))

    # 按特征分组
    results_df['label'] = results_df['feature_name'] + '_' + results_df['model_type'].str.upper()

    x = np.arange(len(results_df))
    colors = ['#1f77b4' if mt == 'nn' else '#ff7f0e' for mt in results_df['model_type']]

    ax.bar(x, results_df['val_mean'], yerr=results_df['val_std'],
           capsize=5, alpha=0.7, color=colors)

    ax.set_ylabel('Validation Spearman', fontsize=12)
    ax.set_title(f'All Experiments Comparison (Seed={RANDOM_SEED})', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df['label'], rotation=45, ha='right', fontsize=9)
    ax.axhline(0, color='red', linestyle='--', alpha=0.3)
    ax.grid(True, alpha=0.3, axis='y')

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#1f77b4', label='Neural Network'),
        Patch(facecolor='#ff7f0e', label='Random Forest')
    ]
    ax.legend(handles=legend_elements)

    plt.tight_layout()
    plt.savefig('all_results_comparison_seed2024.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"对比图已保存: all_results_comparison_seed2024.png")


if __name__ == "__main__":
    main()
