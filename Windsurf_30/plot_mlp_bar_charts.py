"""
plot_mlp_bar_charts.py - MLP结构对比柱状图（最终优化版，优先使用单调性过滤后数据）
新增功能：基于原始全量数据（model_comparison.csv）绘制全部候选结构的 R² 和 RMSE 柱状图
"""

import json
import re
import warnings
from pathlib import Path
from typing import Dict, Optional, List, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

from data_utils import set_global_seed, to_serializable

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
COLOR_RMSE = '#2CA02C'
COLOR_ACCENT = '#F18F01'


def load_comparison_data(model_dir: Path) -> pd.DataFrame:
    filtered_path = model_dir / 'model_comparison_filtered.csv'
    raw_path = model_dir / 'model_comparison.csv'
    if filtered_path.exists():
        df = pd.read_csv(filtered_path)
        print(f"      已加载单调性过滤后数据: {filtered_path} ({len(df)} 个结构)")
    elif raw_path.exists():
        df = pd.read_csv(raw_path)
        print(f"      警告: 未找到过滤后数据，使用原始数据: {raw_path} ({len(df)} 个结构)")
    else:
        raise FileNotFoundError(f"模型对比文件不存在: {filtered_path} 或 {raw_path}")
    if df.empty:
        raise ValueError(f"模型对比文件为空")
    return df


def clean_dataframe(df: pd.DataFrame, target: str) -> pd.DataFrame:
    needed_cols = [f'test_R2_{target}', f'test_RMSE_{target}']
    initial_len = len(df)
    clean_df = df.dropna(subset=needed_cols)
    if len(clean_df) < initial_len:
        removed = initial_len - len(clean_df)
        warnings.warn(f"目标 {target}：移除了 {removed} 行含有缺失值的数据。", UserWarning)
    return clean_df


def load_best_structure(model_dir: Path) -> Optional[Dict]:
    opt_path = model_dir / 'optimal_structure.json'
    if opt_path.exists():
        try:
            with open(opt_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            structure_str = data.get('structure_string', '')
            parts = structure_str.split('-')
            hidden = ()
            if len(parts) >= 3:
                try:
                    hidden = tuple(int(p) for p in parts[1:-1])
                except ValueError:
                    hidden = ()
            perf = data.get('performance', {})
            return {
                'structure': hidden,
                'structure_str': structure_str,
                'test_r2_pl': perf.get('test_R2_PL', 0),
                'test_r2_me': perf.get('test_R2_ME', 0),
            }
        except Exception as e:
            warnings.warn(f"读取 optimal_structure.json 失败: {e}", UserWarning)

    summary_path = model_dir / 'training_summary.json'
    if summary_path.exists():
        try:
            with open(summary_path, 'r', encoding='utf-8') as f:
                summary = json.load(f)
            best = summary.get('best_model', {})
            if best:
                return {
                    'structure': best.get('structure', ()),
                    'structure_str': best.get('structure_string', ''),
                    'test_r2_pl': best.get('test_metrics', {}).get('R2_PL', 0),
                    'test_r2_me': best.get('test_metrics', {}).get('R2_ME', 0),
                }
        except Exception as e:
            warnings.warn(f"读取 training_summary.json 失败: {e}", UserWarning)

    print("      警告: 未找到有效的最优结构信息，图表中将不标注最佳模型")
    return None


def get_best_index_in_clean_df(df_clean: pd.DataFrame, best_structure: Optional[Dict]) -> Optional[int]:
    if best_structure is None:
        return None
    target_struct = best_structure.get('structure')
    if target_struct:
        def parse_structure(s: str) -> tuple:
            try:
                cleaned = s.strip('()[]').replace(' ', '')
                return tuple(int(x) for x in cleaned.split(','))
            except:
                return ()
        for idx, row in df_clean.iterrows():
            if parse_structure(row['structure']) == target_struct:
                return idx
    target_str = best_structure.get('structure_str', '')
    if target_str:
        for idx, row in df_clean.iterrows():
            if target_str in row['structure'] or row['structure'] in target_str:
                return idx
    return None


def format_structure_label(structure_str: str) -> str:
    numbers = re.findall(r'\d+', structure_str)
    if len(numbers) >= 2:
        return f"{numbers[0]}\n{numbers[1]}"
    return structure_str


def draw_dual_axis_bars(ax, x, r2_values, rmse_values, target_name,
                        show_xticks=True, xlabel=''):
    width = 0.35
    offset = width / 2
    ax1 = ax
    ax1.bar(x - offset, r2_values, width, color=COLOR_SECONDARY,
            alpha=0.8, edgecolor='black', linewidth=0.8, hatch='///',
            label=f'Test R² ({target_name})')
    ax1.set_ylabel('Test R² Score', color=COLOR_SECONDARY, fontsize=11, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=COLOR_SECONDARY)
    ax1.set_ylim([0, 1.1])
    ax2 = ax1.twinx()
    ax2.bar(x + offset, rmse_values, width, color=COLOR_RMSE,
            alpha=0.8, edgecolor='black', linewidth=0.8, hatch='\\\\',
            label=f'Test RMSE ({target_name})')
    ax2.set_ylabel('Test RMSE', color=COLOR_RMSE, fontsize=11, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=COLOR_RMSE)
    if len(rmse_values) > 0 and rmse_values.max() > 0:
        ax2.set_ylim([0, rmse_values.max() * 1.1])
    else:
        ax2.set_ylim([0, 1])
    if show_xticks:
        ax1.set_xticks(x)
    else:
        ax1.set_xticks([])
    if xlabel:
        ax1.set_xlabel(xlabel, fontsize=11, fontweight='bold')
    return ax1, ax2


def plot_combined_bar_charts(df: pd.DataFrame, best_info: Optional[Dict],
                             output_path: Path, filename: str) -> None:
    set_global_seed(42)
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    targets = [('PL', 'Absolute Pressure Loss'), ('ME', 'Measurement Error')]
    cleaned = {}
    for target, _ in targets:
        df_clean = clean_dataframe(df, target)
        if not df_clean.empty:
            cleaned[target] = df_clean.reset_index(drop=True)
    for idx, (target, target_name) in enumerate(targets):
        if target not in cleaned or cleaned[target].empty:
            axes[idx].set_visible(False)
            print(f"      警告: 目标 {target} 清洗后无数据，跳过子图")
            continue
        df_clean = cleaned[target]
        x = np.arange(len(df_clean))
        structures_raw = df_clean['structure'].values
        structures = [format_structure_label(s) for s in structures_raw]
        best_idx = get_best_index_in_clean_df(df_clean, best_info)
        r2_test = df_clean[f'test_R2_{target}'].values
        rmse_test = df_clean[f'test_RMSE_{target}'].values
        ax1, ax2 = draw_dual_axis_bars(
            axes[idx], x, r2_test, rmse_test, target_name,
            show_xticks=(idx == 1),
            xlabel='MLP Structure (n = first layer, m = second layer)' if idx == 1 else ''
        )
        if idx == 1:
            n_struct = len(structures)
            if n_struct > 15:
                step = max(1, n_struct // 10)
                indices = range(0, n_struct, step)
                ax1.set_xticks(x[indices])
                ax1.set_xticklabels([structures[i] for i in indices], fontsize=8, rotation=0, ha='center')
            else:
                ax1.set_xticklabels(structures, fontsize=8, rotation=0, ha='center')
        else:
            ax1.set_xticklabels([])
        if best_idx is not None and 0 <= best_idx < len(x):
            ax1.axvline(x=best_idx, color='red', linestyle='--', alpha=0.5, linewidth=2)
            if idx == 0:
                ax1.text(best_idx, 1.05, '★', ha='center', va='bottom',
                         fontsize=12, fontweight='bold', color='red')
        ax1.set_title(f'{target_name} ({target}) Prediction Performance',
                      fontsize=12, fontweight='bold', pad=15)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left',
                   framealpha=0.9, fontsize=8)
        ax1.grid(True, alpha=0.3, linestyle='-', axis='y')
    plt.tight_layout()
    plt.savefig(output_path / filename, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"      图表已保存: {output_path / filename}")
    plt.close()


def plot_r2_only_bar_chart(df: pd.DataFrame, best_info: Optional[Dict],
                           output_path: Path, filename: str) -> None:
    set_global_seed(42)
    df_clean = df.dropna(subset=['test_R2_PL', 'test_R2_ME']).reset_index(drop=True)
    if df_clean.empty:
        print("      警告: R² 数据全部缺失，跳过绘图")
        return
    x = np.arange(len(df_clean))
    structures_raw = df_clean['structure'].values
    structures = [format_structure_label(s) for s in structures_raw]
    width = 0.35
    pl_r2 = df_clean['test_R2_PL'].values
    me_r2 = df_clean['test_R2_ME'].values
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, pl_r2, width, label='PL (Pressure Loss)',
                   color=COLOR_PRIMARY, alpha=0.8, edgecolor='black', linewidth=0.8)
    bars2 = ax.bar(x + width/2, me_r2, width, label='ME (Measurement Error)',
                   color=COLOR_ACCENT, alpha=0.8, edgecolor='black', linewidth=0.8)
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=7)
    best_idx = get_best_index_in_clean_df(df_clean, best_info)
    if best_idx is not None and 0 <= best_idx < len(x):
        ax.axvline(x=best_idx, color='red', linestyle='--', alpha=0.5, linewidth=2)
        ax.text(best_idx, 1.05, '★', ha='center', va='bottom',
                fontsize=14, fontweight='bold', color='red')
    ax.set_xlabel('MLP Structure (n = first layer, m = second layer)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Test R² Score', fontsize=12, fontweight='bold')
    ax.set_title('MLP Structure Comparison - Test R² Performance',
                 fontsize=13, fontweight='bold', pad=20)
    n_struct = len(structures)
    if n_struct > 15:
        step = max(1, n_struct // 10)
        indices = range(0, n_struct, step)
        ax.set_xticks(x[indices])
        ax.set_xticklabels([structures[i] for i in indices], fontsize=8, rotation=0, ha='center')
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(structures, fontsize=8, rotation=0, ha='center')
    ax.set_ylim([0, 1.15])
    ax.legend(loc='upper left', framealpha=0.9, fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='-', axis='y')
    plt.tight_layout()
    plt.savefig(output_path / filename, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"      图表已保存: {output_path / filename}")
    plt.close()


def plot_rmse_only_bar_chart(df: pd.DataFrame, best_info: Optional[Dict],
                             output_path: Path, filename: str) -> None:
    set_global_seed(42)
    df_clean = df.dropna(subset=['test_RMSE_PL', 'test_RMSE_ME']).reset_index(drop=True)
    if df_clean.empty:
        print("      警告: RMSE 数据全部缺失，跳过绘图")
        return
    x = np.arange(len(df_clean))
    structures_raw = df_clean['structure'].values
    structures = [format_structure_label(s) for s in structures_raw]
    width = 0.35
    pl_rmse = df_clean['test_RMSE_PL'].values
    me_rmse = df_clean['test_RMSE_ME'].values
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, pl_rmse, width, label='PL (Pressure Loss)',
                   color=COLOR_PRIMARY, alpha=0.8, edgecolor='black', linewidth=0.8)
    bars2 = ax.bar(x + width/2, me_rmse, width, label='ME (Measurement Error)',
                   color=COLOR_ACCENT, alpha=0.8, edgecolor='black', linewidth=0.8)
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=7)
    best_idx = get_best_index_in_clean_df(df_clean, best_info)
    if best_idx is not None and 0 <= best_idx < len(x):
        ax.axvline(x=best_idx, color='red', linestyle='--', alpha=0.5, linewidth=2)
        ax.text(best_idx, max(pl_rmse[best_idx], me_rmse[best_idx]) + 0.05,
                '★', ha='center', va='bottom', fontsize=14, fontweight='bold', color='red')
    ax.set_xlabel('MLP Structure (n = first layer, m = second layer)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Test RMSE', fontsize=12, fontweight='bold')
    ax.set_title('MLP Structure Comparison - Test RMSE Performance',
                 fontsize=13, fontweight='bold', pad=20)
    n_struct = len(structures)
    if n_struct > 15:
        step = max(1, n_struct // 10)
        indices = range(0, n_struct, step)
        ax.set_xticks(x[indices])
        ax.set_xticklabels([structures[i] for i in indices], fontsize=8, rotation=0, ha='center')
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(structures, fontsize=8, rotation=0, ha='center')
    max_rmse = max(pl_rmse.max(), me_rmse.max())
    ax.set_ylim([0, max_rmse * 1.15])
    ax.legend(loc='upper left', framealpha=0.9, fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='-', axis='y')
    plt.tight_layout()
    plt.savefig(output_path / filename, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"      图表已保存: {output_path / filename}")
    plt.close()


def plot_raw_data_bar_charts(raw_csv_path: Path, output_path: Path) -> None:
    if not raw_csv_path.exists():
        print(f"      警告: 原始数据文件不存在 {raw_csv_path}，跳过原始全量柱状图生成")
        return
    df_raw = pd.read_csv(raw_csv_path)
    if df_raw.empty:
        print("      警告: 原始数据为空，跳过")
        return
    if 'total_params' in df_raw.columns:
        df_raw = df_raw.sort_values('total_params').reset_index(drop=True)
    else:
        print("      提示: 原始数据缺少 total_params 列，将按结构字符串排序")
        df_raw = df_raw.sort_values('structure').reset_index(drop=True)
    x = np.arange(len(df_raw))
    structures_raw = df_raw['structure'].values
    structures = [format_structure_label(s) for s in structures_raw]
    fig1, ax1 = plt.subplots(figsize=(14, 6))
    width = 0.35
    pl_r2 = df_raw['test_R2_PL'].values
    me_r2 = df_raw['test_R2_ME'].values
    bars1 = ax1.bar(x - width/2, pl_r2, width, label='PL (Pressure Loss)',
                    color=COLOR_PRIMARY, alpha=0.8, edgecolor='black', linewidth=0.8)
    bars2 = ax1.bar(x + width/2, me_r2, width, label='ME (Measurement Error)',
                    color=COLOR_ACCENT, alpha=0.8, edgecolor='black', linewidth=0.8)
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=7)
    ax1.set_xlabel('MLP Structure (n = first layer, m = second layer)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Test R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('All Candidate Structures (Raw Data) - Test R² Performance',
                  fontsize=13, fontweight='bold', pad=20)
    n_struct = len(structures)
    if n_struct > 15:
        step = max(1, n_struct // 12)
        indices = range(0, n_struct, step)
        ax1.set_xticks(x[indices])
        ax1.set_xticklabels([structures[i] for i in indices], fontsize=8, rotation=0, ha='center')
    else:
        ax1.set_xticks(x)
        ax1.set_xticklabels(structures, fontsize=8, rotation=0, ha='center')
    ax1.set_ylim([0, 1.15])
    ax1.legend(loc='upper left', framealpha=0.9, fontsize=9)
    ax1.grid(True, alpha=0.3, linestyle='-', axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'raw_all_structures_r2.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"      原始全量 R² 柱状图已保存: {output_path / 'raw_all_structures_r2.png'}")
    plt.close()
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    pl_rmse = df_raw['test_RMSE_PL'].values
    me_rmse = df_raw['test_RMSE_ME'].values
    bars3 = ax2.bar(x - width/2, pl_rmse, width, label='PL (Pressure Loss)',
                    color=COLOR_PRIMARY, alpha=0.8, edgecolor='black', linewidth=0.8)
    bars4 = ax2.bar(x + width/2, me_rmse, width, label='ME (Measurement Error)',
                    color=COLOR_ACCENT, alpha=0.8, edgecolor='black', linewidth=0.8)
    for bar in bars3:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=7)
    for bar in bars4:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=7)
    ax2.set_xlabel('MLP Structure (n = first layer, m = second layer)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Test RMSE', fontsize=12, fontweight='bold')
    ax2.set_title('All Candidate Structures (Raw Data) - Test RMSE Performance',
                  fontsize=13, fontweight='bold', pad=20)
    if n_struct > 15:
        ax2.set_xticks(x[indices])
        ax2.set_xticklabels([structures[i] for i in indices], fontsize=8, rotation=0, ha='center')
    else:
        ax2.set_xticks(x)
        ax2.set_xticklabels(structures, fontsize=8, rotation=0, ha='center')
    max_rmse = max(pl_rmse.max(), me_rmse.max())
    ax2.set_ylim([0, max_rmse * 1.15])
    ax2.legend(loc='upper left', framealpha=0.9, fontsize=9)
    ax2.grid(True, alpha=0.3, linestyle='-', axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'raw_all_structures_rmse.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"      原始全量 RMSE 柱状图已保存: {output_path / 'raw_all_structures_rmse.png'}")
    plt.close()


def plot_mlp_bar_charts(model_dir: str = './model_training',
                        output_dir: str = './figures') -> Dict:
    print("=" * 60)
    print("MLP结构对比柱状图: plot_mlp_bar_charts.py (优先使用单调性过滤后数据)")
    print("=" * 60)
    set_global_seed(42)
    print("[1/2] 随机种子已固定为42")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    print("[2/2] 正在加载模型对比数据...")
    model_path = Path(model_dir)
    try:
        df = load_comparison_data(model_path)
        print(f"      已加载 {len(df)} 组 MLP 结构对比数据")
    except (FileNotFoundError, ValueError) as e:
        print(f"      错误: {e}")
        return {'structures': [], 'best_structure': ''}
    best_info = load_best_structure(model_path)
    if best_info:
        print(f"      最优模型结构: {best_info.get('structure_str', best_info.get('structure', 'unknown'))}")
    else:
        print("      警告: 未找到最优结构信息，图表中将不标注最佳模型")
    print("\n    生成综合对比子图（基于过滤后数据）...")
    try:
        plot_combined_bar_charts(df, best_info, output_path,
                                 'mlp_comparison_combined_objectives_bar.png')
    except Exception as e:
        print(f"      综合对比子图生成失败: {e}")
    print("    生成简洁R²对比图（基于过滤后数据）...")
    try:
        plot_r2_only_bar_chart(df, best_info, output_path,
                               'mlp_comparison_r2_only_bar.png')
    except Exception as e:
        print(f"      R²对比图生成失败: {e}")
    print("    生成简洁RMSE对比图（基于过滤后数据）...")
    try:
        plot_rmse_only_bar_chart(df, best_info, output_path,
                                 'mlp_comparison_rmse_only_bar.png')
    except Exception as e:
        print(f"      RMSE对比图生成失败: {e}")
    print("\n    生成原始全量数据（全部候选结构）柱状图...")
    raw_csv_path = Path(model_dir) / 'model_comparison.csv'
    try:
        plot_raw_data_bar_charts(raw_csv_path, output_path)
    except Exception as e:
        print(f"      原始全量柱状图生成失败: {e}")
    print("=" * 60)
    print("MLP结构对比柱状图生成完成!")
    print(f"输出目录: {output_path}")
    print("\n生成柱状图:")
    print("  - mlp_comparison_combined_objectives_bar.png (综合子图，基于过滤后数据)")
    print("  - mlp_comparison_r2_only_bar.png (R²并列图，基于过滤后数据)")
    print("  - mlp_comparison_rmse_only_bar.png (RMSE并列图，基于过滤后数据)")
    print("  - raw_all_structures_r2.png (原始全量21个结构R²对比图)")
    print("  - raw_all_structures_rmse.png (原始全量21个结构RMSE对比图)")
    print("=" * 60)
    return {
        'structures': df['structure'].tolist(),
        'best_structure': best_info.get('structure_str', '') if best_info else ''
    }


if __name__ == "__main__":
    result = plot_mlp_bar_charts()
    print(f"\n柱状图生成摘要:")
    print(f"  结构数量: {len(result['structures'])}")
    print(f"  最优结构: {result['best_structure']}")