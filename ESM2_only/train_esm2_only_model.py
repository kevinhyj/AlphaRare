#!/usr/bin/env python3
"""使用纯ESM2 embeddings训练模型"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import spearmanr, pearsonr
import torch
import torch.nn as nn
import torch.optim as optim


class ESM2NN(nn.Module):
    """基于ESM2 embeddings的神经网络"""
    def __init__(self, input_dim=1280, hidden_dims=[512, 256, 128]):
        super(ESM2NN, self).__init__()
        layers = []

        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def train_model(X_train, y_train, X_val, y_val, epochs=300, lr=0.0005):
    """训练模型"""
    input_dim = X_train.shape[1]

    # 转换为tensor
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1)

    # 初始化模型
    model = ESM2NN(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                       factor=0.5, patience=20)

    # 训练
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None

    print(f"开始训练... (epochs={epochs})")
    for epoch in range(epochs):
        # 训练模式
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

        # 验证模式
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)

        train_losses.append(loss.item())
        val_losses.append(val_loss.item())
        scheduler.step(val_loss)

        # 保存最佳模型
        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_model_state = model.state_dict().copy()

        if (epoch + 1) % 30 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}")

    # 加载最佳模型
    model.load_state_dict(best_model_state)
    return model, train_losses, val_losses


def evaluate_model(model, X, y):
    """评估模型"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X)
        predictions = model(X_tensor).numpy().flatten()

    # 计算指标
    mse = mean_squared_error(y, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y, predictions)
    r2 = r2_score(y, predictions)
    spearman_corr, _ = spearmanr(y, predictions)
    pearson_corr, _ = pearsonr(y, predictions)

    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'Spearman': spearman_corr,
        'Pearson': pearson_corr
    }

    return predictions, metrics


def plot_results(y_true, y_pred, split_name, save_path):
    """绘制预测结果"""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('True sensing_fold')
    plt.ylabel('Predicted sensing_fold')
    plt.title(f'{split_name} Set Predictions (ESM2 Only)')

    r2 = r2_score(y_true, y_pred)
    spearman_corr, _ = spearmanr(y_true, y_pred)
    plt.text(0.05, 0.95, f'R² = {r2:.3f}\nSpearman = {spearman_corr:.3f}',
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"图表已保存: {save_path}")
    plt.close()


def main():
    print("=" * 70)
    print("使用纯ESM2 Embeddings训练模型")
    print("=" * 70)

    # 加载数据
    print("\n=== 加载数据 ===")

    # 从combined_AF3_ESM2文件夹中读取ESM2 embeddings
    esm2_file = 'combined_AF3_ESM2/NTD_36_sequences_esm2_t33_650M_UR50D.csv'
    embeddings_df = pd.read_csv(esm2_file, index_col=0)
    activity_df = pd.read_csv('NTD_activity.csv')

    print(f"ESM2 embeddings shape: {embeddings_df.shape}")
    print(f"  - ESM2: {embeddings_df.shape[1]}维 (1280维)")

    # 确保顺序一致
    activity_df = activity_df.set_index('Name')
    activity_df = activity_df.loc[embeddings_df.index]

    X = embeddings_df.values
    y = activity_df['sensing_fold'].values

    print(f"\nX shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"y range: [{y.min():.3f}, {y.max():.3f}]")

    # 划分训练集和测试集
    print("\n=== 划分数据集 ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"测试集: {X_test.shape[0]} 样本")

    # 训练模型
    print("\n=== 训练模型 ===")
    model, train_losses, val_losses = train_model(
        X_train, y_train, X_test, y_test, epochs=300, lr=0.0005
    )

    # 保存模型
    torch.save(model.state_dict(), 'ntd_esm2_model.pth')
    torch.save(model, 'ntd_esm2_model_full.pth')
    print("\n模型已保存: ntd_esm2_model.pth")

    # 绘制训练曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss', alpha=0.7)
    plt.plot(val_losses, label='Val Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training History (ESM2 Only)')
    plt.savefig('esm2_training_history.png', dpi=300)
    plt.close()
    print("训练历史已保存: esm2_training_history.png")

    # 评估模型
    print("\n=== 模型评估 ===")

    # 训练集评估
    train_pred, train_metrics = evaluate_model(model, X_train, y_train)
    print("\n训练集性能:")
    for metric, value in train_metrics.items():
        print(f"  {metric}: {value:.4f}")

    # 测试集评估
    test_pred, test_metrics = evaluate_model(model, X_test, y_test)
    print("\n测试集性能:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")

    # 绘制预测结果
    plot_results(y_train, train_pred, 'Train', 'esm2_train_predictions.png')
    plot_results(y_test, test_pred, 'Test', 'esm2_test_predictions.png')

    # 保存所有序列的预测
    all_pred, _ = evaluate_model(model, X, y)
    results_df = pd.DataFrame({
        'Name': embeddings_df.index,
        'True_sensing_fold': y,
        'Predicted_sensing_fold': all_pred
    })
    results_df.to_csv('esm2_predictions.csv', index=False)
    print("\n预测结果已保存: esm2_predictions.csv")

    print("\n" + "=" * 70)
    print("训练完成！")
    print("=" * 70)
    print(f"\n模型对比:")
    print(f"  AF3 (384维)      - Test Spearman: ~0.15, R²: ~0.08")
    print(f"  AF3+ESM2 (1664维) - Test Spearman: -0.12, R²: -1.62")
    print(f"  ESM2 (1280维)     - Test Spearman: {test_metrics['Spearman']:.4f}, R²: {test_metrics['R2']:.4f}")


if __name__ == "__main__":
    main()
