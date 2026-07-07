import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

# 设置全局样式
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.labelsize'] = 12
matplotlib.rcParams['axes.titlesize'] = 13
matplotlib.rcParams['legend.fontsize'] = 10
matplotlib.rcParams['xtick.labelsize'] = 10
matplotlib.rcParams['ytick.labelsize'] = 10

COLOR_PRIMARY = '#2E86AB'
COLOR_SECONDARY = '#D62728'


def plot_me_with_absolute_error(data_dir='./preprocessed_data',
                                pred_dir='./validation_results',
                                output_fig='./validation_results/figures/me_absolute_error.png',
                                output_excel='./validation_results/me_valid_points.xlsx',
                                error_tol=0.1):
    """
    绘制 ME 真实值 vs 预测值散点图，误差带为 y = x ± error_tol，
    并统计满足绝对误差 ≤ error_tol 的点，导出到 Excel。
    """
    # 1. 加载数据
    y_train_true = np.load(Path(data_dir) / 'Y_train.npy')
    y_test_true = np.load(Path(data_dir) / 'Y_test.npy')
    y_train_pred = np.load(Path(pred_dir) / 'Y_train_pred.npy')
    y_test_pred = np.load(Path(pred_dir) / 'Y_test_pred.npy')

    # 2. 提取 ME 列（索引 1）
    train_true_me = y_train_true[:, 1]
    train_pred_me = y_train_pred[:, 1]
    test_true_me = y_test_true[:, 1]
    test_pred_me = y_test_pred[:, 1]

    # 合并全部数据
    all_true = np.concatenate([train_true_me, test_true_me])
    all_pred = np.concatenate([train_pred_me, test_pred_me])

    # 3. 判断哪些点满足绝对误差 ≤ error_tol
    abs_error = np.abs(all_pred - all_true)
    valid_mask = abs_error <= error_tol
    valid_count = np.sum(valid_mask)
    total_count = len(all_true)

    print(f"总数据点: {total_count}")
    print(f"满足 |预测 - 真实| ≤ {error_tol} 的点数: {valid_count}")
    print(f"占比: {valid_count / total_count * 100:.2f}%")

    # 4. 导出满足条件的点到 Excel
    # 需要知道每个点属于训练集还是测试集，以及原始索引
    # 我们创建一个 DataFrame，包含数据集标识和原始索引（在原始数组中的位置）
    train_indices = np.arange(len(train_true_me))
    test_indices = np.arange(len(test_true_me))

    # 构建完整的数组
    dataset_labels = np.array(['train'] * len(train_true_me) + ['test'] * len(test_true_me))
    original_indices = np.concatenate([train_indices, test_indices])

    df = pd.DataFrame({
        'Dataset': dataset_labels,
        'Index_in_original': original_indices,
        'True_ME': all_true,
        'Predicted_ME': all_pred,
        'Absolute_Error': abs_error,
        'Within_Tolerance': valid_mask
    })

    # 筛选满足条件的行
    df_valid = df[valid_mask].copy()
    df_valid = df_valid.reset_index(drop=True)

    # 保存到 Excel
    excel_path = Path(output_excel)
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df_valid.to_excel(writer, sheet_name=f'ME_error_le_{error_tol}', index=False)
        # 可选：添加一个汇总表
        summary = pd.DataFrame({
            'Total_points': [total_count],
            'Valid_points': [valid_count],
            'Percentage': [f"{valid_count / total_count * 100:.2f}%"],
            'Tolerance': [error_tol]
        })
        summary.to_excel(writer, sheet_name='Summary', index=False)
    print(f"满足条件的点已导出到: {excel_path}")

    # 5. 绘图
    fig, ax = plt.subplots(figsize=(7, 6), dpi=100)

    # 散点图：所有点用主色，满足条件的点可以用不同颜色高亮（可选）
    # 这里为了清晰，将所有点画成主色，但也可将不满足的点画淡灰色。我们简单统一主色。
    ax.scatter(all_true, all_pred, c=COLOR_PRIMARY, alpha=0.7,
               edgecolors='black', s=30, linewidth=0.5, label='All data points')

    # 坐标轴范围（留出 10% 边距）
    min_val = min(all_true.min(), all_pred.min())
    max_val = max(all_true.max(), all_pred.max())
    margin = (max_val - min_val) * 0.1
    ax.set_xlim(min_val - margin, max_val + margin)
    ax.set_ylim(min_val - margin, max_val + margin)

    # 绘制误差带：y = x + error_tol 和 y = x - error_tol（红色虚线）
    x_line = np.linspace(min_val - margin, max_val + margin, 100)
    ax.plot(x_line, x_line + error_tol, color=COLOR_SECONDARY, linestyle='--',
            linewidth=1.5, alpha=0.8, label=f'y = x + {error_tol}')
    ax.plot(x_line, x_line - error_tol, color=COLOR_SECONDARY, linestyle='--',
            linewidth=1.5, alpha=0.8, label=f'y = x - {error_tol}')

    # 标注满足条件的点数量（放在图内）
    textstr = f"Points within ±{error_tol}: {valid_count} / {total_count}\n({valid_count / total_count * 100:.1f}%)"
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_xlabel('True ME', fontweight='bold')
    ax.set_ylabel('Predicted ME', fontweight='bold')
    ax.set_title(f'ME Prediction vs True Value (Absolute Error ≤ {error_tol})', fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', color='#cccccc')
    ax.legend(loc='upper left', frameon=True, fancybox=False, edgecolor='gray')
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()

    # 保存图片
    fig_path = Path(output_fig)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"图表已保存至: {fig_path}")
    plt.close()

    return valid_count, total_count, df_valid


if __name__ == "__main__":
    # 请根据实际路径调整
    valid_cnt, total_cnt, _ = plot_me_with_absolute_error(
        data_dir='./preprocessed_data',
        pred_dir='./validation_results',
        output_fig='./validation_results/figures/me_absolute_error.png',
        output_excel='./validation_results/me_valid_points.xlsx',
        error_tol=0.1
    )