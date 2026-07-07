"""
plot_prediction_comparison_separate.py
生成两个独立的预测对比散点图：
- PL 图：有效点 (n=88)，X轴：PL (CFD)，Y轴：PL (ANN)  （PL 加粗斜体）
- ME 图：有效点 (n=44)，X轴：ME (CFD)，Y轴：ME (ANN)  （ME 加粗斜体）
辅助线为 ±10% 误差界限，无标题，所有文字加粗。
轴标签字号已调小（16），PL/ME 字号相应变小。
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
import joblib

# ========== 字体设置：轴标签字号调小 ==========
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 18          # 全局基础字体（保持不变）
matplotlib.rcParams['axes.labelsize'] = 16     # 轴标签字号（从18调小至16）
matplotlib.rcParams['legend.fontsize'] = 16    # 图例字号（保持不变）
matplotlib.rcParams['xtick.labelsize'] = 16    # X轴刻度字号（保持不变）
matplotlib.rcParams['ytick.labelsize'] = 16    # Y轴刻度字号（保持不变）
matplotlib.rcParams['axes.labelweight'] = 'bold'   # 轴标签加粗
matplotlib.rcParams['font.weight'] = 'bold'        # 全局字体加粗

# 路径配置
model_dir = Path('./model_training')
data_dir = Path('./preprocessed_data')
output_dir = Path('./图片')
output_dir.mkdir(parents=True, exist_ok=True)

def calculate_relative_error(y_true, y_pred, eps=1e-10):
    return np.abs((y_pred - y_true) / (y_true + eps)) * 100

def load_data():
    model = joblib.load(model_dir / 'best_mlp_model.pkl')
    scaler_X = joblib.load(data_dir / 'scaler_X.pkl')
    scaler_Y = joblib.load(data_dir / 'scaler_Y.pkl')
    X_train_scaled = np.load(data_dir / 'X_train_scaled.npy')
    X_test_scaled = np.load(data_dir / 'X_test_scaled.npy')
    Y_train_orig = np.load(data_dir / 'Y_train.npy')
    Y_test_orig = np.load(data_dir / 'Y_test.npy')
    return model, scaler_X, scaler_Y, X_train_scaled, X_test_scaled, Y_train_orig, Y_test_orig

def plot_single_prediction(y_true, y_pred, target_name, error_bound, valid_count, filename):
    rel_error = calculate_relative_error(y_true, y_pred)
    valid_mask = rel_error <= error_bound
    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]

    fig, ax = plt.subplots(figsize=(8, 7.5), dpi=100)
    ax.scatter(y_true_valid, y_pred_valid, c='#2E86AB', alpha=0.7, edgecolors='black',
               s=40, linewidth=0.8, label=f'Valid Data (n={valid_count})', zorder=3)

    if target_name == 'ME':
        max_val = max(y_true_valid.max(), y_pred_valid.max()) * 1.05
        max_val = max(max_val, 0.1)
        min_val = min(y_true_valid.min(), y_pred_valid.min(), 0)
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
    else:
        max_val = max(y_true_valid.max(), y_pred_valid.max()) * 1.1
        max_val = max(max_val, 10)
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)

    bound_ratio = error_bound / 100.0
    x_ref = np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 100)
    ax.plot(x_ref, (1 + bound_ratio) * x_ref, 'r--', linewidth=2, alpha=0.8,
            label=f'+{error_bound:.0f}% Error Bound')
    ax.plot(x_ref, (1 - bound_ratio) * x_ref, 'r--', linewidth=2, alpha=0.8,
            label=f'-{error_bound:.0f}% Error Bound')

    # 标签：加粗斜体（\mathbf{\mathit{}}），括号普通加粗
    if target_name == 'PL':
        label_x = r'$\mathbf{\mathit{PL}}$ (CFD)'
        label_y = r'$\mathbf{\mathit{PL}}$ (ANN)'
    else:
        label_x = r'$\mathbf{\mathit{ME}}$ (CFD)'
        label_y = r'$\mathbf{\mathit{ME}}$ (ANN)'

    ax.set_xlabel(label_x)
    ax.set_ylabel(label_y)

    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='upper left', framealpha=0.9, prop={'weight': 'bold'})

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"图表已保存: {output_dir / filename}")

def plot_prediction_comparison():
    print("正在加载模型和数据...")
    model, scaler_X, scaler_Y, X_train_scaled, X_test_scaled, Y_train_orig, Y_test_orig = load_data()

    print("进行预测...")
    Y_train_pred_scaled = model.predict(X_train_scaled)
    Y_test_pred_scaled = model.predict(X_test_scaled)
    Y_train_pred = scaler_Y.inverse_transform(Y_train_pred_scaled)
    Y_test_pred = scaler_Y.inverse_transform(Y_test_pred_scaled)

    Y_true = np.vstack([Y_train_orig, Y_test_orig])
    Y_pred = np.vstack([Y_train_pred, Y_test_pred])

    error_bound = 10.0
    print(f"相对误差界限: ±{error_bound}%")

    y_true_pl = Y_true[:, 0]
    y_pred_pl = Y_pred[:, 0]
    rel_error_pl = calculate_relative_error(y_true_pl, y_pred_pl)
    valid_count_pl = np.sum(rel_error_pl <= error_bound)
    print(f"PL: 有效点 {valid_count_pl} / {len(y_true_pl)}")
    plot_single_prediction(y_true_pl, y_pred_pl, 'PL', error_bound, valid_count_pl, 'prediction_comparison_PL.png')

    y_true_me = Y_true[:, 1]
    y_pred_me = Y_pred[:, 1]
    rel_error_me = calculate_relative_error(y_true_me, y_pred_me)
    valid_count_me = np.sum(rel_error_me <= error_bound)
    print(f"ME: 有效点 {valid_count_me} / {len(y_true_me)}")
    plot_single_prediction(y_true_me, y_pred_me, 'ME', error_bound, valid_count_me, 'prediction_comparison_ME.png')

if __name__ == "__main__":
    plot_prediction_comparison()