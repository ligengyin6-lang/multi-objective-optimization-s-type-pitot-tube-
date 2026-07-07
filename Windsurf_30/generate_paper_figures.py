"""
generate_paper_figures.py - EDA可视化（论文图表生成中枢，优化版）

优化内容：
- 增加数据有效性检查（无穷值、缺失值过滤）
- Pareto前沿图增加指数拟合曲线（可选）
- 统一配色方案（符合论文风格）
- 改进散点矩阵图（对角线直方图，非对角线散点）
- 箱线图 x 轴标签旋转优化
- 增加异常处理，单个图表失败不影响整体
- 支持多种输出格式（png, pdf, svg）
- 统一从 data_utils 导入 to_serializable 和 setup_academic_style
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional, Tuple
import logging

import matplotlib.pyplot as plt
import matplotlib
from scipy.optimize import curve_fit

from data_utils import set_global_seed, to_serializable, setup_academic_style

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("generate_paper_figures")

# 使用统一的学术样式
setup_academic_style()

# 统一配色方案
COLOR_PRIMARY = '#2E86AB'
COLOR_SECONDARY = '#D62728'
COLOR_ACCENT = '#F18F01'
COLOR_GRAY = '#7F8C8D'


def load_raw_data_for_eda(prep_dir: Path) -> pd.DataFrame:
    data_path = prep_dir / 'data_prepared.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"未找到原始数据文件: {data_path}\n请先运行 prepare_data.py 生成数据。")
    df = pd.read_csv(data_path)
    df = df.dropna(how='all')
    logger.info(f"原始数据加载成功，形状: {df.shape}")
    return df


def load_pareto_for_eda(opt_dir: Path) -> Optional[pd.DataFrame]:
    pareto_path = opt_dir / 'pareto_solutions.csv'
    if not pareto_path.exists():
        logger.warning(f"未找到Pareto解集文件 {pareto_path}，将跳过Pareto前沿图")
        return None
    df = pd.read_csv(pareto_path)
    if 'PL' not in df.columns or 'ME' not in df.columns:
        logger.warning("Pareto数据缺少 PL 或 ME 列，将跳过")
        return None
    df = df[['PL', 'ME']].dropna()
    if len(df) < 2:
        logger.warning("Pareto数据点不足2个，将跳过")
        return None
    logger.info(f"Pareto数据加载成功，样本数: {len(df)}")
    return df


def check_data_validity(df: pd.DataFrame, col_names: List[str]) -> bool:
    if df.empty:
        logger.error("DataFrame 为空")
        return False
    for col in col_names:
        if col not in df.columns:
            logger.warning(f"列 {col} 不存在")
            continue
        if np.any(np.isinf(df[col])):
            logger.warning(f"列 {col} 包含无穷值，将替换为 NaN")
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        missing = df[col].isna().sum()
        if missing > 0:
            logger.warning(f"列 {col} 有 {missing} 个缺失值")
    return True


def exp_decay(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * np.exp(-b * x) + c


def fit_pareto_curve(pl: np.ndarray, me: np.ndarray) -> Tuple[Optional[callable], Optional[float]]:
    if len(pl) < 4:
        return None, None
    try:
        a_init = max(me.max() - me.min(), 1e-6)
        b_init = 0.12
        c_init = me.min()
        popt, _ = curve_fit(exp_decay, pl, me, p0=[a_init, b_init, c_init],
                            bounds=([0, 1e-6, -np.inf], [np.inf, 10, np.inf]), maxfev=5000)
        me_fit = exp_decay(pl, *popt)
        ss_res = np.sum((me - me_fit) ** 2)
        ss_tot = np.sum((me - np.mean(me)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
        return lambda x: exp_decay(x, *popt), r2
    except Exception as e:
        logger.warning(f"Pareto 指数拟合失败: {e}")
        return None, None


def plot_data_distribution(df: pd.DataFrame, output_path: Path, fmt: str = 'png') -> None:
    set_global_seed(42)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    n_cols = len(numeric_cols)
    if n_cols == 0:
        logger.warning("无数值列，跳过数据分布图")
        return
    n_rows = (n_cols + 2) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 4 * n_rows))
    axes_flat = axes.flatten()
    for idx, (col, ax) in enumerate(zip(numeric_cols, axes_flat)):
        data = df[col].dropna()
        ax.hist(data, bins=30, color=COLOR_PRIMARY, alpha=0.7, edgecolor='black')
        ax.set_xlabel(col, fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='-')
        mean_val = data.mean()
        ax.axvline(mean_val, color=COLOR_SECONDARY, linestyle='--', linewidth=2,
                   label=f'Mean: {mean_val:.2f}')
        ax.legend(fontsize=9)
    for idx in range(n_cols, len(axes_flat)):
        axes_flat[idx].set_visible(False)
    plt.tight_layout()
    file_path = output_path / f'eda_data_distribution.{fmt}'
    plt.savefig(file_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"图表已保存: {file_path}")


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path, fmt: str = 'png') -> None:
    set_global_seed(42)
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) < 2:
        logger.warning("特征数不足2，跳过热力图")
        return
    corr_matrix = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr_matrix, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr_matrix.columns)))
    ax.set_yticks(np.arange(len(corr_matrix.columns)))
    ax.set_xticklabels(corr_matrix.columns, fontsize=10, rotation=45, ha='right')
    ax.set_yticklabels(corr_matrix.columns, fontsize=10)
    for i in range(len(corr_matrix.columns)):
        for j in range(len(corr_matrix.columns)):
            ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                    ha="center", va="center", color="black", fontsize=9)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Correlation Coefficient', fontsize=11, fontweight='bold')
    ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold', pad=20)
    plt.tight_layout()
    file_path = output_path / f'eda_correlation_heatmap.{fmt}'
    plt.savefig(file_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"图表已保存: {file_path}")


def plot_pareto_frontier(pareto_df: pd.DataFrame, output_path: Path, fmt: str = 'png',
                         add_fit_curve: bool = True) -> None:
    set_global_seed(42)
    if pareto_df is None or len(pareto_df) < 2:
        logger.warning("Pareto数据点不足，跳过前沿图")
        return
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(pareto_df['PL'], pareto_df['ME'],
               c=COLOR_PRIMARY, s=50, alpha=0.7,
               edgecolors='black', linewidth=0.5, label='Pareto solutions')
    if add_fit_curve:
        fit_func, r2 = fit_pareto_curve(pareto_df['PL'].values, pareto_df['ME'].values)
        if fit_func is not None:
            x_line = np.linspace(pareto_df['PL'].min(), pareto_df['PL'].max(), 200)
            y_line = fit_func(x_line)
            ax.plot(x_line, y_line, 'r--', linewidth=2, alpha=0.8,
                    label=f'Exponential fit (R²={r2:.3f})')
    min_pl_idx = pareto_df['PL'].idxmin()
    min_pl_pl = pareto_df.loc[min_pl_idx, 'PL']
    min_pl_me = pareto_df.loc[min_pl_idx, 'ME']
    ax.scatter(min_pl_pl, min_pl_me, s=200, c=COLOR_SECONDARY, marker='*',
               edgecolors='black', linewidth=1.5,
               label=f'Min PL: ({min_pl_pl:.3f}, {min_pl_me:.3f})')
    min_me_idx = pareto_df['ME'].idxmin()
    min_me_pl = pareto_df.loc[min_me_idx, 'PL']
    min_me_me = pareto_df.loc[min_me_idx, 'ME']
    ax.scatter(min_me_pl, min_me_me, s=200, c=COLOR_ACCENT, marker='*',
               edgecolors='black', linewidth=1.5,
               label=f'Min ME: ({min_me_pl:.3f}, {min_me_me:.3f})')
    ideal_pl = pareto_df['PL'].min()
    ideal_me = pareto_df['ME'].min()
    ax.scatter(ideal_pl, ideal_me, s=300, c='green', marker='X',
               edgecolors='black', linewidth=2,
               label=f'Ideal Point: ({ideal_pl:.3f}, {ideal_me:.3f})')
    ax.set_xlabel('PL (Absolute Pressure Loss)', fontsize=12, fontweight='bold')
    ax.set_ylabel('ME (Measurement Error)', fontsize=12, fontweight='bold')
    ax.set_title('Pareto Frontier - Multi-Objective Optimization Results',
                 fontsize=13, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='-')
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    plt.tight_layout()
    file_path = output_path / f'eda_pareto_frontier.{fmt}'
    plt.savefig(file_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"图表已保存: {file_path}")


def plot_scatter_matrix(df: pd.DataFrame, output_path: Path, fmt: str = 'png') -> None:
    set_global_seed(42)
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) < 2 or len(numeric_df) < 10:
        logger.warning("数据不足，跳过散点矩阵图")
        return
    if len(numeric_df.columns) > 6:
        numeric_df = numeric_df.iloc[:, :6]
    n_cols = len(numeric_df.columns)
    fig, axes = plt.subplots(n_cols, n_cols, figsize=(3 * n_cols, 3 * n_cols))
    for i, col_i in enumerate(numeric_df.columns):
        for j, col_j in enumerate(numeric_df.columns):
            ax = axes[i, j]
            if i == j:
                ax.hist(numeric_df[col_i], bins=20, color=COLOR_PRIMARY,
                        alpha=0.7, edgecolor='black')
                ax.set_title(col_i, fontsize=10, fontweight='bold')
            else:
                ax.scatter(numeric_df[col_j], numeric_df[col_i],
                           c=COLOR_PRIMARY, alpha=0.6, s=10, edgecolors='none')
                ax.set_xlabel(col_j, fontsize=9)
                ax.set_ylabel(col_i, fontsize=9)
            ax.tick_params(axis='both', labelsize=8)
            ax.grid(True, alpha=0.3, linestyle='-')
    plt.suptitle('Scatter Matrix of Features', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    file_path = output_path / f'eda_scatter_matrix.{fmt}'
    plt.savefig(file_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"图表已保存: {file_path}")


def plot_boxplots(df: pd.DataFrame, output_path: Path, fmt: str = 'png') -> None:
    set_global_seed(42)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        logger.warning("无数值数据，跳过箱线图")
        return
    n_cols = len(numeric_df.columns)
    fig_width = max(10, int(n_cols * 1.5))
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    data_list = [numeric_df[col].dropna().values for col in numeric_df.columns]
    bp = ax.boxplot(data_list, patch_artist=True)
    ax.set_xticklabels(numeric_df.columns, rotation=45, ha='right')
    n_boxes = len(bp['boxes'])
    colors = [COLOR_PRIMARY] * n_boxes
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xlabel('Features', fontsize=12, fontweight='bold')
    ax.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax.set_title('Box Plot of Features', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='-', axis='y')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    file_path = output_path / f'eda_boxplots.{fmt}'
    plt.savefig(file_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"图表已保存: {file_path}")


def generate_paper_figures(prep_dir: str = './prepared_data',
                           opt_dir: str = './optimization_results',
                           output_dir: str = './figures',
                           fmt: str = 'png',
                           add_pareto_fit: bool = True) -> List[str]:
    print("=" * 60)
    print("EDA可视化: generate_paper_figures.py (优化版)")
    print("=" * 60)
    set_global_seed(42)
    logger.info("随机种子已固定为42")
    prep_path = Path(prep_dir)
    opt_path = Path(opt_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"输出目录: {out_path}")
    try:
        raw_df = load_raw_data_for_eda(prep_path)
        check_data_validity(raw_df, raw_df.columns.tolist())
    except FileNotFoundError as e:
        logger.error(str(e))
        return []
    pareto_df = load_pareto_for_eda(opt_path)
    generated = []
    try:
        logger.info("生成数据分布图...")
        plot_data_distribution(raw_df, out_path, fmt)
        generated.append(f'eda_data_distribution.{fmt}')
    except Exception as e:
        logger.error(f"数据分布图生成失败: {e}")
    try:
        logger.info("生成相关性热力图...")
        plot_correlation_heatmap(raw_df, out_path, fmt)
        generated.append(f'eda_correlation_heatmap.{fmt}')
    except Exception as e:
        logger.error(f"相关性热力图生成失败: {e}")
    try:
        logger.info("生成Pareto前沿图...")
        if pareto_df is not None:
            plot_pareto_frontier(pareto_df, out_path, fmt, add_fit_curve=add_pareto_fit)
            generated.append(f'eda_pareto_frontier.{fmt}')
        else:
            logger.warning("跳过Pareto前沿图（无数据）")
    except Exception as e:
        logger.error(f"Pareto前沿图生成失败: {e}")
    try:
        logger.info("生成散点矩阵图...")
        plot_scatter_matrix(raw_df, out_path, fmt)
        generated.append(f'eda_scatter_matrix.{fmt}')
    except Exception as e:
        logger.error(f"散点矩阵图生成失败: {e}")
    try:
        logger.info("生成数据箱线图...")
        plot_boxplots(raw_df, out_path, fmt)
        generated.append(f'eda_boxplots.{fmt}')
    except Exception as e:
        logger.error(f"箱线图生成失败: {e}")
    description = f"""EDA可视化图表说明（优化版）
===================================
生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
输出格式: {fmt.upper()}

图表列表:
"""
    for fname in generated:
        description += f"  - {fname}\n"
    description += f"""
优化说明:
  - 统一配色方案，符合论文要求
  - 增加数据有效性检查（无穷值、缺失值）
  - Pareto 前沿增加指数拟合曲线（可选）
  - 散点矩阵图对角改为直方图
  - 箱线图 x 轴标签旋转优化
  - 增加异常处理，单图失败不影响整体
"""
    desc_file = out_path / 'eda_figures_description.txt'
    desc_file.write_text(description, encoding='utf-8')
    logger.info(f"说明文档已保存: {desc_file}")
    print("=" * 60)
    print("EDA可视化完成!")
    print(f"输出目录: {out_path}")
    print(f"生成图表数量: {len(generated)}")
    print("=" * 60)
    return generated


if __name__ == "__main__":
    files = generate_paper_figures(fmt='png', add_pareto_fit=True)
    print(f"\n成功生成 {len(files)} 个图表文件。")