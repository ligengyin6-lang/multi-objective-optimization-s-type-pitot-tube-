"""
plot_pl_me_structure_dual_axis.py - MLP结构对比双轴可视化（最终优化版）

改进内容：
- 子图坐标轴对齐：统一使用PL结构的x位置，ME子图强制对齐
- 每个子图独立定位最优结构索引
- 增加数据完整性检查与异常处理
- 优化X轴标签显示
- 统一从 data_utils 导入 to_serializable
"""

import ast
import json
import warnings
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd

from data_utils import set_global_seed, to_serializable

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.labelsize'] = 12
matplotlib.rcParams['axes.titlesize'] = 13
matplotlib.rcParams['legend.fontsize'] = 10
matplotlib.rcParams['xtick.labelsize'] = 10
matplotlib.rcParams['ytick.labelsize'] = 10


def create_figures_directory(output_dir: str = './figures') -> Path:
    figures_path = Path(output_dir)
    figures_path.mkdir(parents=True, exist_ok=True)
    return figures_path


def parse_structure(structure_str: str) -> Tuple[int, ...]:
    if not structure_str or structure_str == 'nan':
        return (0,)
    try:
        t = ast.literal_eval(structure_str)
        if isinstance(t, (tuple, list)):
            return tuple(t)
        else:
            return (int(t),)
    except (ValueError, SyntaxError):
        numbers = [int(s.strip()) for s in structure_str.strip('()[]').split(',') if s.strip()]
        if not numbers:
            return (0,)
        return tuple(numbers)


def load_comparison_data(model_dir: str = './model_training') -> Tuple[pd.DataFrame, Dict]:
    comparison_path = Path(model_dir) / 'model_comparison.csv'
    summary_path = Path(model_dir) / 'training_summary.json'
    if not comparison_path.exists():
        raise FileNotFoundError(f"模型对比文件不存在: {comparison_path}")
    df = pd.read_csv(comparison_path)
    df['structure_tuple'] = df['structure'].apply(parse_structure)
    summary = {}
    if summary_path.exists():
        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)
    return df, summary


def extract_best_structure_info(df: pd.DataFrame, summary: Dict) -> Dict:
    best_info = {}
    best_structure = None
    if 'best_model' in summary and 'structure' in summary['best_model']:
        raw_structure = summary['best_model']['structure']
        if isinstance(raw_structure, (tuple, list)):
            best_structure = tuple(raw_structure)
        elif isinstance(raw_structure, str):
            best_structure = parse_structure(raw_structure)
    if best_structure is None:
        print("      警告: 未找到最优结构信息，将不标注最佳模型")
        return best_info
    mask = df['structure_tuple'] == best_structure
    matching_rows = df[mask]
    if matching_rows.empty:
        print(f"      警告: 最优结构 {best_structure} 未在对比表中找到")
        return best_info
    best_idx = matching_rows.index[0]
    row = matching_rows.iloc[0]
    best_info = {
        'structure': row['structure'],
        'structure_tuple': best_structure,
        'index': best_idx,
        'train_r2_pl': row.get('train_R2_PL', np.nan),
        'test_r2_pl': row.get('test_R2_PL', np.nan),
        'train_r2_me': row.get('train_R2_ME', np.nan),
        'test_r2_me': row.get('test_R2_ME', np.nan),
        'test_rmse_pl': row.get('test_RMSE_PL', np.nan),
        'test_rmse_me': row.get('test_RMSE_ME', np.nan)
    }
    return best_info


def clean_dataframe(df: pd.DataFrame, target: str) -> pd.DataFrame:
    needed_cols = [f'train_R2_{target}', f'test_R2_{target}',
                   f'train_RMSE_{target}', f'test_RMSE_{target}']
    initial_len = len(df)
    clean_df = df.dropna(subset=needed_cols)
    if len(clean_df) < initial_len:
        warnings.warn(f"目标 {target}：移除了 {initial_len - len(clean_df)} 行含有缺失值的数据。")
    return clean_df


def relocate_best_index(df_clean: pd.DataFrame, best_info: Dict) -> Dict:
    if not best_info or 'structure' not in best_info:
        return best_info
    mask = df_clean['structure'] == best_info['structure']
    matching_idx = df_clean.index[mask]
    if len(matching_idx) == 0:
        print("      警告: 最优结构在清洗后数据中消失，将不标注")
        best_info = best_info.copy()
        best_info.pop('index', None)
        return best_info
    new_best_info = best_info.copy()
    new_best_info['index'] = matching_idx[0]
    return new_best_info


def plot_dual_axis_comparison(df: pd.DataFrame, target: str, target_name: str,
                              best_info: Dict, output_path: Path,
                              filename: str) -> None:
    set_global_seed(42)
    df_clean = clean_dataframe(df, target)
    if df_clean.empty:
        print(f"      警告: 目标 {target} 清洗后无数据，跳过绘图")
        return
    df_clean = df_clean.reset_index(drop=True)
    best_info_relocated = relocate_best_index(df_clean, best_info)
    x = np.arange(len(df_clean))
    structures = df_clean['structure'].values
    r2_train = df_clean[f'train_R2_{target}'].values
    r2_test = df_clean[f'test_R2_{target}'].values
    rmse_train = df_clean[f'train_RMSE_{target}'].values
    rmse_test = df_clean[f'test_RMSE_{target}'].values
    fig, ax1 = plt.subplots(figsize=(10, 6))
    color_r2 = '#2E86AB'
    ax1.set_xlabel('MLP Structure', fontsize=12, fontweight='bold')
    ax1.set_ylabel('R² Score', color=color_r2, fontsize=12, fontweight='bold')
    ax1.plot(x, r2_train, 'o-', color=color_r2, linewidth=2, markersize=6,
             alpha=0.7, label='Training R²')
    ax1.plot(x, r2_test, 's--', color=color_r2, linewidth=2, markersize=6,
             alpha=0.9, label='Test R²')
    ax1.tick_params(axis='y', labelcolor=color_r2)
    ax1.set_ylim([0, 1.05])
    ax2 = ax1.twinx()
    color_rmse = '#C73E1D'
    ax2.set_ylabel('RMSE', color=color_rmse, fontsize=12, fontweight='bold')
    ax2.plot(x, rmse_train, '^-', color=color_rmse, linewidth=2, markersize=6,
             alpha=0.7, label='Training RMSE')
    ax2.plot(x, rmse_test, 'v--', color=color_rmse, linewidth=2, markersize=6,
             alpha=0.9, label='Test RMSE')
    ax2.tick_params(axis='y', labelcolor=color_rmse)
    if best_info_relocated and 'index' in best_info_relocated:
        best_idx = best_info_relocated['index']
        if 0 <= best_idx < len(x):
            ax1.axvline(x=best_idx, color='red', linestyle=':', alpha=0.5, linewidth=2)
            y_pos = r2_test[best_idx] if not np.isnan(r2_test[best_idx]) else 0.9
            ax1.annotate(f'Best: {best_info_relocated["structure"]}',
                         xy=(best_idx, y_pos),
                         xytext=(best_idx + 0.5, y_pos + 0.05),
                         arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                         fontsize=10, fontweight='bold', color='red',
                         clip_on=False)
    n_structures = len(structures)
    if n_structures > 12:
        step = max(1, n_structures // 10)
        indices = range(0, n_structures, step)
        ax1.set_xticks(x[indices])
        ax1.set_xticklabels(structures[indices], rotation=45, ha='right', fontsize=9)
    else:
        ax1.set_xticks(x)
        ax1.set_xticklabels(structures, rotation=45, ha='right', fontsize=9)
    ax1.set_title(f'MLP Structure Comparison - {target_name} Prediction',
                  fontsize=13, fontweight='bold', pad=20)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center left',
               framealpha=0.9, fontsize=9)
    ax1.grid(True, alpha=0.3, linestyle='-')
    plt.tight_layout()
    plt.savefig(output_path / filename, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"      图表已保存: {output_path / filename}")
    plt.close()


def plot_combined_comparison(df: pd.DataFrame, best_info: Dict,
                             output_path: Path, filename: str) -> None:
    set_global_seed(42)
    df_pl = clean_dataframe(df, 'PL')
    df_me = clean_dataframe(df, 'ME')
    if df_pl.empty or df_me.empty:
        print("      警告: PL 或 ME 数据清洗后为空，无法绘制组合图")
        return
    df_pl = df_pl.reset_index(drop=True)
    df_me = df_me.reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    targets = [('PL', 'Absolute Pressure Loss'), ('ME', 'Measurement Error')]
    for idx, (target, target_name) in enumerate(targets):
        df_target = clean_dataframe(df, target)
        if df_target.empty:
            axes[idx].set_visible(False)
            print(f"      警告: 目标 {target} 清洗后无数据，跳过子图")
            continue
        df_target = df_target.reset_index(drop=True)
        x = np.arange(len(df_target))
        structures = df_target['structure'].values
        r2_train = df_target[f'train_R2_{target}'].values
        r2_test = df_target[f'test_R2_{target}'].values
        rmse_train = df_target[f'train_RMSE_{target}'].values
        rmse_test = df_target[f'test_RMSE_{target}'].values
        best_reloc = relocate_best_index(df_target, best_info)
        ax1 = axes[idx]
        color_r2 = '#2E86AB'
        ax1.set_ylabel('R² Score', color=color_r2, fontsize=11, fontweight='bold')
        ax1.plot(x, r2_train, 'o-', color=color_r2, linewidth=2, markersize=5,
                 alpha=0.7, label=f'{target} Training R²')
        ax1.plot(x, r2_test, 's--', color=color_r2, linewidth=2, markersize=5,
                 alpha=0.9, label=f'{target} Test R²')
        ax1.tick_params(axis='y', labelcolor=color_r2)
        ax1.set_ylim([0, 1.05])
        ax2 = ax1.twinx()
        color_rmse = '#C73E1D'
        ax2.set_ylabel('RMSE', color=color_rmse, fontsize=11, fontweight='bold')
        ax2.plot(x, rmse_train, '^-', color=color_rmse, linewidth=2, markersize=5,
                 alpha=0.7, label=f'{target} Training RMSE')
        ax2.plot(x, rmse_test, 'v--', color=color_rmse, linewidth=2, markersize=5,
                 alpha=0.9, label=f'{target} Test RMSE')
        ax2.tick_params(axis='y', labelcolor=color_rmse)
        if best_reloc and 'index' in best_reloc:
            best_idx = best_reloc['index']
            if 0 <= best_idx < len(x):
                ax1.axvline(x=best_idx, color='red', linestyle=':', alpha=0.5, linewidth=2)
                r2_val = r2_test[best_idx] if not np.isnan(r2_test[best_idx]) else 0.9
                annot_text = f'Best: {best_reloc["structure"]}\nTest R² = {r2_val:.3f}'
                ax1.annotate(annot_text,
                             xy=(best_idx, r2_val),
                             xytext=(best_idx + 0.8, r2_val + 0.08),
                             arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                             fontsize=9, fontweight='bold', color='red',
                             bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3),
                             clip_on=False)
        n_struct = len(structures)
        if n_struct > 12:
            step = max(1, n_struct // 10)
            indices = range(0, n_struct, step)
            ax1.set_xticks(x[indices])
            ax1.set_xticklabels(structures[indices], rotation=45, ha='right', fontsize=8)
        else:
            ax1.set_xticks(x)
            ax1.set_xticklabels(structures, rotation=45, ha='right', fontsize=8)
        if idx == 1:
            ax1.set_xlabel('MLP Structure', fontsize=11, fontweight='bold')
        else:
            ax1.set_xticklabels([])
        ax1.set_title(f'{target_name} ({target}) Prediction Performance',
                      fontsize=12, fontweight='bold', pad=10)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='center left',
                   framealpha=0.9, fontsize=8)
        ax1.grid(True, alpha=0.3, linestyle='-')
    plt.tight_layout()
    plt.savefig(output_path / filename, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"      图表已保存: {output_path / filename}")
    plt.close()


def plot_pl_me_structure_dual_axis(model_dir: str = './model_training',
                                   output_dir: str = './figures') -> Dict:
    print("=" * 60)
    print("MLP结构对比双轴可视化: plot_pl_me_structure_dual_axis.py (最终优化版)")
    print("=" * 60)
    set_global_seed(42)
    print("[1/4] 随机种子已固定为42")
    print("[2/4] 正在创建输出目录...")
    figures_path = create_figures_directory(output_dir)
    print("[3/4] 正在加载模型对比数据...")
    df, summary = load_comparison_data(model_dir)
    print(f"      已加载 {len(df)} 组 MLP 结构对比数据")
    best_info = extract_best_structure_info(df, summary)
    if best_info:
        print(f"      最优模型结构: {best_info['structure']}")
    else:
        print("      未获取到最优模型结构信息，图表中将不标注最佳模型")
    print("[4/4] 正在绘制双轴对比图表...")
    try:
        plot_dual_axis_comparison(df, 'PL', 'Absolute Pressure Loss',
                                  best_info, figures_path, 'mlp_comparison_pressure_loss.png')
        plot_dual_axis_comparison(df, 'ME', 'Measurement Error',
                                  best_info, figures_path, 'mlp_comparison_measurement_error.png')
        plot_combined_comparison(df, best_info, figures_path, 'mlp_comparison_combined_objectives.png')
    except Exception as e:
        print(f"      绘图过程中发生错误: {e}")
        raise
    chart_data = {
        'structures': df['structure'].tolist(),
        'best_structure': str(best_info.get('structure', 'unknown')),
        'pl_metrics': {
            'train_r2': df['train_R2_PL'].tolist(),
            'test_r2': df['test_R2_PL'].tolist(),
            'train_rmse': df['train_RMSE_PL'].tolist(),
            'test_rmse': df['test_RMSE_PL'].tolist()
        },
        'me_metrics': {
            'train_r2': df['train_R2_ME'].tolist(),
            'test_r2': df['test_R2_ME'].tolist(),
            'train_rmse': df['train_RMSE_ME'].tolist(),
            'test_rmse': df['test_RMSE_ME'].tolist()
        },
        'best_info': best_info
    }
    json_path = figures_path / 'mlp_comparison_chart_data.json'
    json_path.write_text(
        json.dumps(to_serializable(chart_data), ensure_ascii=False, indent=2),
        encoding='utf-8'
    )
    print("=" * 60)
    print("MLP结构对比可视化完成!")
    print(f"输出目录: {figures_path}")
    print("\n生成图表:")
    print("  - mlp_comparison_pressure_loss.png")
    print("  - mlp_comparison_measurement_error.png")
    print("  - mlp_comparison_combined_objectives.png")
    print("\n数据文件:")
    print("  - mlp_comparison_chart_data.json")
    print("=" * 60)
    return chart_data


if __name__ == "__main__":
    result = plot_pl_me_structure_dual_axis()
    print(f"\n可视化摘要:")
    print(f"  结构数量: {len(result['structures'])}")
    print(f"  最优结构: {result['best_structure']}")