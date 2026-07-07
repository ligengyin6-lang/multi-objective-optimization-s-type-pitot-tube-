"""
plot_predictions_15pct_export.py - 绘制 ±15% 相对误差带散点图（无 y=x 线），统计满足条件点数，导出 Excel

输入：
  - 预处理数据目录：'./preprocessed_data'（含 Y_train.npy, Y_test.npy）
  - 预测结果目录：'./validation_results'（含 Y_train_pred.npy, Y_test_pred.npy）
输出：
  - 图片：'./validation_results/figures/prediction_scatter_15pct_no_y=x.png'
  - Excel：'./validation_results/predictions_with_15pct_flag.xlsx'
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

# 全局样式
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


def load_data(data_dir='./preprocessed_data', pred_dir='./validation_results'):
    """加载真实值和预测值（原始尺度）"""
    y_train_true = np.load(Path(data_dir) / 'Y_train.npy')
    y_test_true = np.load(Path(data_dir) / 'Y_test.npy')
    y_train_pred = np.load(Path(pred_dir) / 'Y_train_pred.npy')
    y_test_pred = np.load(Path(pred_dir) / 'Y_test_pred.npy')

    y_true = np.concatenate([y_train_true, y_test_true], axis=0)
    y_pred = np.concatenate([y_train_pred, y_test_pred], axis=0)

    # 记录数据集归属
    dataset_labels = np.array(['train'] * len(y_train_true) + ['test'] * len(y_test_true))
    original_indices = np.concatenate([np.arange(len(y_train_true)), np.arange(len(y_test_true))])

    return y_true, y_pred, dataset_labels, original_indices


def calculate_relative_error(y_true, y_pred, eps=1e-10):
    """计算相对误差（百分比）"""
    return np.abs((y_pred - y_true) / (np.abs(y_true) + eps)) * 100


def plot_scatter_with_stats(y_true, y_pred, output_fig, error_pct=15):
    """
    绘制 PL 和 ME 散点图（无 y=x 线），添加相对误差带，并在图中标注满足条件的点数
    """
    pl_true = y_true[:, 0]
    pl_pred = y_pred[:, 0]
    me_true = y_true[:, 1]
    me_pred = y_pred[:, 1]

    # 计算相对误差
    pl_rel_err = calculate_relative_error(pl_true, pl_pred)
    me_rel_err = calculate_relative_error(me_true, me_pred)

    # 统计满足条件（相对误差 ≤ error_pct）的点数
    pl_valid = pl_rel_err <= error_pct
    me_valid = me_rel_err <= error_pct
    both_valid = pl_valid & me_valid

    n_pl_valid = np.sum(pl_valid)
    n_me_valid = np.sum(me_valid)
    n_both = np.sum(both_valid)
    total = len(y_true)

    print(f"总样本数: {total}")
    print(f"PL 相对误差 ≤ {error_pct}%: {n_pl_valid} ({n_pl_valid/total*100:.1f}%)")
    print(f"ME 相对误差 ≤ {error_pct}%: {n_me_valid} ({n_me_valid/total*100:.1f}%)")
    print(f"同时满足 PL 和 ME: {n_both} ({n_both/total*100:.1f}%)")

    # 创建子图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=100)
    targets = [('PL', pl_true, pl_pred, pl_rel_err, pl_valid),
               ('ME', me_true, me_pred, me_rel_err, me_valid)]

    for idx, (name, true_vals, pred_vals, rel_err, valid_mask) in enumerate(targets):
        ax = axes[idx]

        # 散点图：满足条件的用主色，不满足的用浅灰色（可选）
        # 为清晰，所有点用同色，但可在图例中说明
        ax.scatter(true_vals, pred_vals, c=COLOR_PRIMARY, alpha=0.7,
                   edgecolors='black', s=30, linewidth=0.5, label='All data points')

        # 坐标轴范围
        min_val = min(true_vals.min(), pred_vals.min())
        max_val = max(true_vals.max(), pred_vals.max())
        margin = (max_val - min_val) * 0.1
        ax.set_xlim(min_val - margin, max_val + margin)
        ax.set_ylim(min_val - margin, max_val + margin)

        # 相对误差带（红色虚线）
        bound_ratio = error_pct / 100.0
        x_line = np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 100)
        ax.plot(x_line, (1 + bound_ratio) * x_line, color=COLOR_SECONDARY,
                linestyle='--', linewidth=1.5, alpha=0.8, label=f'+{error_pct}% Error Bound')
        ax.plot(x_line, (1 - bound_ratio) * x_line, color=COLOR_SECONDARY,
                linestyle='--', linewidth=1.5, alpha=0.8, label=f'-{error_pct}% Error Bound')

        # 添加统计文本
        valid_cnt = np.sum(valid_mask)
        textstr = f"Within ±{error_pct}%: {valid_cnt} / {total}\n({valid_cnt/total*100:.1f}%)"
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.set_xlabel('True Value', fontweight='bold')
        ax.set_ylabel('Predicted Value', fontweight='bold')
        ax.set_title(f'{name} Prediction vs True Value', fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', color='#cccccc')
        ax.set_aspect('equal', adjustable='box')
        ax.legend(loc='upper left', frameon=True, fancybox=False, edgecolor='gray')

    plt.tight_layout()
    Path(output_fig).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_fig, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"图片已保存至: {output_fig}")
    plt.close()

    # 返回统计信息供导出
    return {
        'total': total,
        'pl_valid': n_pl_valid,
        'me_valid': n_me_valid,
        'both_valid': n_both,
        'pl_rel_err': pl_rel_err,
        'me_rel_err': me_rel_err,
        'pl_valid_mask': pl_valid,
        'me_valid_mask': me_valid
    }


def export_to_excel(y_true, y_pred, dataset_labels, original_indices, stats, output_excel, error_pct=15):
    """导出所有预测值到 Excel，包含是否满足条件的标记"""
    # 准备数据
    df = pd.DataFrame({
        'Dataset': dataset_labels,
        'Original_Index': original_indices,
        'True_PL': y_true[:, 0],
        'Pred_PL': y_pred[:, 0],
        'RelError_PL_%': stats['pl_rel_err'],
        'True_ME': y_true[:, 1],
        'Pred_ME': y_pred[:, 1],
        'RelError_ME_%': stats['me_rel_err'],
        'PL_within_15pct': stats['pl_valid_mask'],
        'ME_within_15pct': stats['me_valid_mask'],
        'Both_within_15pct': stats['pl_valid_mask'] & stats['me_valid_mask']
    })

    # 创建满足条件的子集
    df_pl_valid = df[df['PL_within_15pct']].copy()
    df_me_valid = df[df['ME_within_15pct']].copy()
    df_both_valid = df[df['Both_within_15pct']].copy()

    # 汇总统计表
    summary = pd.DataFrame({
        'Metric': ['Total samples',
                   f'PL RelError ≤ {error_pct}%',
                   f'ME RelError ≤ {error_pct}%',
                   f'Both PL and ME ≤ {error_pct}%'],
        'Count': [stats['total'], stats['pl_valid'], stats['me_valid'], stats['both_valid']],
        'Percentage': [100.0,
                       stats['pl_valid']/stats['total']*100,
                       stats['me_valid']/stats['total']*100,
                       stats['both_valid']/stats['total']*100]
    })

    # 写入 Excel
    output_path = Path(output_excel)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='All_Predictions', index=False)
        df_pl_valid.to_excel(writer, sheet_name=f'PL_Within_{error_pct}pct', index=False)
        df_me_valid.to_excel(writer, sheet_name=f'ME_Within_{error_pct}pct', index=False)
        df_both_valid.to_excel(writer, sheet_name=f'Both_Within_{error_pct}pct', index=False)
        summary.to_excel(writer, sheet_name='Summary', index=False)

    print(f"Excel 文件已保存至: {output_path}")
    print(f"  包含 sheets: All_Predictions, PL_Within_{error_pct}pct, ME_Within_{error_pct}pct, Both_Within_{error_pct}pct, Summary")


if __name__ == "__main__":
    # 路径配置（可修改）
    DATA_DIR = './preprocessed_data'
    PRED_DIR = './validation_results'
    OUTPUT_FIG = './validation_results/figures/prediction_scatter_15pct_no_y=x.png'
    OUTPUT_EXCEL = './validation_results/predictions_with_15pct_flag.xlsx'
    ERROR_PCT = 15

    # 加载数据
    y_true, y_pred, dataset_labels, original_indices = load_data(DATA_DIR, PRED_DIR)

    # 绘图并获取统计
    stats = plot_scatter_with_stats(y_true, y_pred, OUTPUT_FIG, error_pct=ERROR_PCT)

    # 导出 Excel
    export_to_excel(y_true, y_pred, dataset_labels, original_indices, stats, OUTPUT_EXCEL, error_pct=ERROR_PCT)

    print("\n完成！")