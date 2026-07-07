#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_correlation_heatmap.py
基于124组原始数据计算变量间相关系数热力图。
字体：刻度标签等 26，颜色条标签 40。
数据来源：优先从 preprocessed_data 目录加载原始数据（X_train.npy, Y_train.npy）
输出：PNG图片，保存在 ./图片/ 目录下
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# ========== 全局字体设置 ==========
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 26
plt.rcParams['xtick.labelsize'] = 26
plt.rcParams['ytick.labelsize'] = 26
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['font.weight'] = 'bold'


def parse_args():
    parser = argparse.ArgumentParser(description="基于原始数据绘制相关系数热力图")
    parser.add_argument("--data-file", type=str, default=None,
                        help="可选的原始数据文件路径 (CSV/Excel)，若未提供则从 preprocessed_data 加载")
    parser.add_argument("--data-dir", type=str, default="./preprocessed_data",
                        help="预处理数据目录，用于加载原始数据（X_train.npy, Y_train.npy）")
    parser.add_argument("--columns", type=str, nargs='+',
                        default=['pitch', 'yaw', 'T', 'Re', 'PL', 'ME'],
                        help="需要分析的列名，默认: pitch yaw T Re PL ME")
    parser.add_argument("--output-dir", type=str, default="./图片",
                        help="输出目录，默认: ./图片")
    return parser.parse_args()


def load_raw_data_from_preprocessed(data_dir: str) -> pd.DataFrame:
    """从预处理目录加载原始数据（未缩放的特征和目标）"""
    data_dir = Path(data_dir)
    # 加载未缩放的特征和标签
    X = np.load(data_dir / 'X_train.npy')      # 原始特征 (pitch, yaw, T, Re)
    Y = np.load(data_dir / 'Y_train.npy')      # 原始目标 (PL, ME)

    # 合并为 DataFrame
    feature_names = ['pitch', 'yaw', 'T', 'Re']
    target_names = ['PL', 'ME']
    data = np.hstack([X, Y])
    df = pd.DataFrame(data, columns=feature_names + target_names)
    print(f"从预处理目录加载数据: {len(df)} 个样本")
    return df


def load_raw_data_from_file(file_path: str) -> pd.DataFrame:
    """从 CSV/Excel 文件加载数据"""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")
    if file_path.suffix == '.csv':
        df = pd.read_csv(file_path)
    elif file_path.suffix in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {file_path.suffix}")
    return df


def plot_heatmap(corr_matrix: pd.DataFrame, output_path: Path) -> None:
    """动态调整尺寸并绘制热力图"""
    n_vars = len(corr_matrix)
    fig_width = max(12, n_vars * 0.8)
    fig_height = max(10, n_vars * 0.7)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    im = ax.imshow(corr_matrix.values, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)

    ax.set_xticks(np.arange(n_vars))
    ax.set_yticks(np.arange(n_vars))
    ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right', fontsize=26)
    ax.set_yticklabels(corr_matrix.index, fontsize=26)

    if n_vars <= 15:
        for i in range(n_vars):
            for j in range(n_vars):
                ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                        ha="center", va="center", color="black", fontsize=20, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Correlation Coefficient', fontsize=40, fontweight='bold')
    cbar.ax.tick_params(labelsize=26)

    ax.grid(False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"热力图已保存至: {output_path} (尺寸: {fig_width:.1f}×{fig_height:.1f} 英寸)")


def main():
    args = parse_args()

    # 加载数据
    if args.data_file is not None and Path(args.data_file).exists():
        print(f"从指定文件加载数据: {args.data_file}")
        df = load_raw_data_from_file(args.data_file)
    else:
        print(f"从预处理目录加载原始数据: {args.data_dir}")
        df = load_raw_data_from_preprocessed(args.data_dir)

    print(f"数据形状: {df.shape}，样本数: {len(df)}")

    # 选择相关列
    available_cols = [col for col in args.columns if col in df.columns]
    missing = set(args.columns) - set(available_cols)
    if missing:
        print(f"警告: 以下列不存在，将被忽略: {missing}")
    if not available_cols:
        raise ValueError("没有找到任何指定的列，请检查列名。")
    df_selected = df[available_cols]
    print(f"实际用于计算的列: {list(df_selected.columns)}")

    # 计算相关系数矩阵
    corr = df_selected.corr()
    print("\n相关系数矩阵:")
    print(corr.round(3))

    # 输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'correlation_heatmap_124samples.png'

    plot_heatmap(corr, output_path)
    print("完成！")


if __name__ == "__main__":
    main()