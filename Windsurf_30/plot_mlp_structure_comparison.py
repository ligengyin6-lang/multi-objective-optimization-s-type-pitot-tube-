# -*- coding: utf-8 -*-
"""
MLP 结构对比柱状图（独立 RMSE 纵坐标）
- PL 图 RMSE 上限 = PL_RMSE_max × 1.2
- ME 图 RMSE 上限 = ME_RMSE_max × 1.2
- 已剔除 R² 负值结构
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.labelsize'] = 12
matplotlib.rcParams['axes.titlesize'] = 13
matplotlib.rcParams['legend.fontsize'] = 10
matplotlib.rcParams['xtick.labelsize'] = 10
matplotlib.rcParams['ytick.labelsize'] = 10

# ============================================
# 1. 数据
# ============================================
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

# 剔除 R² 为负的结构
df = df[(df['test_R2_PL'] >= 0) & (df['test_R2_ME'] >= 0)]
print("保留的结构:", df['structure'].tolist())

def format_label(s):
    nums = s.strip('()').split(',')
    return f"{nums[0]}\n{nums[1]}" if len(nums) == 2 else s
df['xlabel'] = df['structure'].apply(format_label)

# ============================================
# 2. 分别计算 RMSE 上限（独立，各 1.2 倍）
# ============================================
rmse_pl_max = df['test_RMSE_PL'].max()
rmse_me_max = df['test_RMSE_ME'].max()
rmse_pl_upper = rmse_pl_max * 1.2
rmse_me_upper = rmse_me_max * 1.2

print(f"PL 图的 RMSE 上限: {rmse_pl_upper:.2f}")
print(f"ME 图的 RMSE 上限: {rmse_me_upper:.4f}")

# ============================================
# 3. 绘图函数（独立纵轴）
# ============================================
def plot_dual_axis(df, target, title, ylabel_left, ylabel_right,
                   filename, rmse_upper, show_labels=True, output_dir='./图形'):
    os.makedirs(output_dir, exist_ok=True)
    x = np.arange(len(df))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # 左轴：R²
    r2 = df[f'test_R2_{target}'].values
    bars1 = ax1.bar(x - width/2, r2, width, color='#D62728', alpha=0.8,
                    edgecolor='black', linewidth=0.8, hatch='///', label='Test R²')
    ax1.set_ylabel(ylabel_left, color='#D62728', fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#D62728')
    ax1.set_ylim(0, 1.05)
    if show_labels:
        for bar, val in zip(bars1, r2):
            ax1.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    # 右轴：RMSE（独立上限）
    rmse = df[f'test_RMSE_{target}'].values
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, rmse, width, color='#2CA02C', alpha=0.8,
                    edgecolor='black', linewidth=0.8, hatch='\\\\', label='Test RMSE')
    ax2.set_ylabel(ylabel_right, color='#2CA02C', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#2CA02C')
    ax2.set_ylim(0, rmse_upper)
    if show_labels:
        for bar, val in zip(bars2, rmse):
            ax2.text(bar.get_x() + bar.get_width()/2, val + 0.02 * rmse_upper,
                     f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    # X 轴
    ax1.set_xticks(x)
    ax1.set_xticklabels(df['xlabel'], fontsize=9, rotation=0, ha='center')
    ax1.set_xlabel('MLP Structure (n = first layer, m = second layer)', fontsize=11, fontweight='bold')

    # 最优模型星标（R² 最大）
    best_idx = np.argmax(r2)
    ax1.axvline(x=best_idx, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
    ax1.text(best_idx, 1.02, '★', ha='center', va='bottom', fontsize=14, fontweight='bold', color='red')

    # 图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)

    ax1.set_title(title, fontsize=13, fontweight='bold', pad=20)
    ax1.grid(True, axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"图表已保存: {save_path}")

# ============================================
# 4. 生成图表
# ============================================
plot_dual_axis(df, 'PL',
               'MLP Structure Comparison - Absolute Pressure Loss Prediction',
               'Test R² Score (Pressure Loss)', 'Test RMSE (Pressure Loss)',
               filename='压力损失预测对比图.png',
               rmse_upper=rmse_pl_upper,
               show_labels=True)

plot_dual_axis(df, 'ME',
               'MLP Structure Comparison - Measurement Error Prediction',
               'Test R² Score (Measurement Error)', 'Test RMSE (Measurement Error)',
               filename='测量误差预测对比图.png',
               rmse_upper=rmse_me_upper,
               show_labels=True)

print("\n✅ 图表已生成（PL 和 ME 使用独立的 RMSE 纵坐标，分别为最大值的 1.2 倍）")
print(f"保留结构: {df['structure'].tolist()}")
print(f"PL 图右轴范围: [0, {rmse_pl_upper:.2f}]")
print(f"ME 图右轴范围: [0, {rmse_me_upper:.4f}]")