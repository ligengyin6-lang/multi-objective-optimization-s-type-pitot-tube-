# -*- coding: utf-8 -*-
"""
MLP 结构对比柱状图（两图均无标题，RMSE 纵坐标 1.6 倍，字体增大且全部加粗）
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

# ========== 字体大幅增大 ==========
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 18          # 全局基础字体
plt.rcParams['axes.labelsize'] = 18     # 轴标签
plt.rcParams['axes.titlesize'] = 20     # 标题（虽不用，但保留）
plt.rcParams['legend.fontsize'] = 16    # 图例
plt.rcParams['xtick.labelsize'] = 14    # X轴刻度
plt.rcParams['ytick.labelsize'] = 14    # Y轴刻度

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fmt", type=str, default="png", choices=["png", "pdf"])
    parser.add_argument("--show-labels", action="store_true", default=True)
    parser.add_argument("--output-dir", type=str, default="./图形")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ========== 数据 ==========
    data = {
        'structure': ['(2,2)', '(2,3)', '(2,4)', '(4,2)', '(4,3)', '(4,4)',
                      '(6,2)', '(6,3)', '(6,4)', '(8,2)', '(8,3)', '(8,4)'],
        'test_R2_PL': [0.6540, -0.0140, 0.7933, 0.9840, 0.9692, 0.9793,
                       0.6220, 0.9659, 0.9799, 0.9737, 0.7126, 0.9906],
        'test_RMSE_PL': [118.67, 203.17, 91.74, 25.53, 35.41, 29.04,
                         124.05, 37.28, 28.60, 32.72, 108.17, 19.58],
        'test_R2_ME': [0.6723, -0.0734, 0.8254, 0.9492, 0.9498, 0.9669,
                       0.6423, 0.9618, 0.9596, 0.9497, 0.2305, 0.9805],
        'test_RMSE_ME': [0.1884, 0.3410, 0.1375, 0.0742, 0.0737, 0.0598,
                         0.1969, 0.0644, 0.0662, 0.0738, 0.2887, 0.0459]
    }
    df = pd.DataFrame(data)

    # 保留指定结构（移除 (2,3)）
    keep = ['(2,2)', '(2,4)', '(4,2)', '(4,3)', '(4,4)', '(6,3)', '(6,4)', '(8,2)', '(8,4)']
    df = df[df['structure'].isin(keep)].copy()
    df['xlabel'] = df['structure'].apply(lambda s: s.strip('()').replace(',', '\n'))

    # RMSE 上限 = 1.6 倍
    rmse_pl_max = df['test_RMSE_PL'].max()
    rmse_me_max = df['test_RMSE_ME'].max()
    rmse_pl_upper = rmse_pl_max * 1.6
    rmse_me_upper = rmse_me_max * 1.6

    # ========== 绘图函数（所有文字加粗） ==========
    def plot_dual_axis(df, target, ylabel_left, ylabel_right, filename, rmse_upper,
                       show_title=False, show_labels=True):
        x = np.arange(len(df))
        width = 0.35

        fig, ax1 = plt.subplots(figsize=(14, 7))

        # R²（红色）
        r2 = df[f'test_R2_{target}'].values
        bars1 = ax1.bar(x - width/2, r2, width, color='#D62728', alpha=0.8,
                        edgecolor='black', linewidth=0.8, hatch='///', label='Test R²')
        ax1.set_ylabel(ylabel_left, color='#D62728', fontweight='bold')
        ax1.tick_params(axis='y', labelcolor='#D62728')
        ax1.set_ylim(0, 1.05)
        if show_labels:
            for bar, val in zip(bars1, r2):
                if val >= 0:
                    ax1.text(bar.get_x()+bar.get_width()/2, val+0.02, f'{val:.3f}',
                             ha='center', va='bottom', fontsize=14, fontweight='bold')

        # RMSE（绿色）
        rmse = df[f'test_RMSE_{target}'].values
        ax2 = ax1.twinx()
        bars2 = ax2.bar(x + width/2, rmse, width, color='#2CA02C', alpha=0.8,
                        edgecolor='black', linewidth=0.8, hatch='\\\\', label='Test RMSE')
        ax2.set_ylabel(ylabel_right, color='#2CA02C', fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='#2CA02C')
        ax2.set_ylim(0, rmse_upper)
        if show_labels:
            for bar, val in zip(bars2, rmse):
                ax2.text(bar.get_x()+bar.get_width()/2, val+0.03*rmse_upper, f'{val:.2f}',
                         ha='center', va='bottom', fontsize=14, fontweight='bold')

        # X轴标签
        ax1.set_xticks(x)
        ax1.set_xticklabels(df['xlabel'], rotation=0, ha='center')
        ax1.set_xlabel('MLP Structure (n = first layer, m = second layer)', fontweight='bold')

        # 刻度数字加粗
        for label in ax1.get_xticklabels():
            label.set_fontweight('bold')
        for label in ax1.get_yticklabels():
            label.set_fontweight('bold')
        for label in ax2.get_yticklabels():
            label.set_fontweight('bold')

        # 最优模型星标
        best_idx = np.argmax(r2)
        ax1.axvline(x=best_idx, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
        ax1.text(best_idx, 1.02, '★', ha='center', va='bottom', fontsize=20, color='red', fontweight='bold')

        # 图例（加粗）
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1+lines2, labels1+labels2, loc='upper left', framealpha=0.9,
                   prop={'weight': 'bold', 'size': 16})

        # 标题（show_title=False，不添加）
        if show_title:
            ax1.set_title(f'MLP Structure Comparison - {target} Prediction', pad=20, fontweight='bold')

        ax1.grid(True, axis='y', alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"{filename}.{args.fmt}"), dpi=300, bbox_inches='tight')
        plt.close()

    # 压力损失图（无标题）
    plot_dual_axis(df, 'PL',
                   'Test R² Score (Pressure Loss)', 'Test RMSE (Pressure Loss)',
                   '压力损失预测对比图', rmse_pl_upper, show_title=False, show_labels=args.show_labels)

    # 测量误差图（无标题）
    plot_dual_axis(df, 'ME',
                   'Test R² Score (Measurement Error)', 'Test RMSE (Measurement Error)',
                   '测量误差预测对比图', rmse_me_upper, show_title=False, show_labels=args.show_labels)

    print("✅ 图表生成完成！所有文字均已加粗，RMSE 纵坐标 1.6 倍，字体已增大。")

if __name__ == "__main__":
    main()