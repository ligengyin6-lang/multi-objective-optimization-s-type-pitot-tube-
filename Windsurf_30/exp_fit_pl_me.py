"""
exp_fit_pl_me.py - 双目标关联量化（优化拟合版）

改进内容：
- 改进初始参数估计：基于数据端点计算 a, b, c 初始值
- 放宽边界：c 允许负值，b 上限增大到 50
- 默认使用 'trf' 算法，对残差不敏感
- 增加稳健拟合选项（Huber损失），降低异常值影响
- 增加数据平滑选项（移动平均），减少噪声
- 增加拟合质量诊断与建议
- 统一从 data_utils 导入指数模型和拟合函数、绘图样式
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple
import json

from data_utils import (
    set_global_seed,
    detect_outliers_3sigma,
    to_serializable,
    setup_academic_style,
    exp_decay_model,
)
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit, least_squares
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False


def _initial_guess(pl: np.ndarray, me: np.ndarray) -> Tuple[float, float, float]:
    """改进的初始参数估计"""
    c_init = np.min(me)
    a_init = np.max(me) - c_init
    mid_pl = (np.max(pl) + np.min(pl)) / 2
    idx_mid = np.argmin(np.abs(pl - mid_pl))
    y_mid = me[idx_mid]
    if a_init > 0 and (y_mid - c_init) > 0:
        b_init = -np.log((y_mid - c_init) / a_init) / mid_pl
        b_init = max(0.01, min(b_init, 10))
    else:
        b_init = 0.1
    return a_init, b_init, c_init


def fit_exponential_robust(x: np.ndarray, y: np.ndarray, loss: str = 'huber',
                           bounds: Tuple = ([0, 0, -np.inf], [np.inf, 50, np.inf])) -> Dict:
    def residuals(p):
        return y - exp_decay_model(x, p[0], p[1], p[2])
    result = least_squares(residuals, _initial_guess(x, y), bounds=bounds, loss=loss, max_nfev=5000)
    a, b, c = result.x
    y_fit = exp_decay_model(x, a, b, c)
    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        'success': True,
        'a': a, 'b': b, 'c': c,
        'r2': r2,
        'nfev': result.nfev
    }


def fit_exponential(pl: np.ndarray, me: np.ndarray, r2_threshold: float = 0.8,
                    robust: bool = True, smooth: bool = False, window: int = 5) -> Dict:
    if len(pl) < 5:
        return {'success': False, 'error': '样本数不足', 'qualified': False}
    if smooth and len(pl) > window:
        if window % 2 == 0:
            window += 1
        sort_idx = np.argsort(pl)
        pl_sorted = pl[sort_idx]
        me_sorted = me[sort_idx]
        me_smoothed = uniform_filter1d(me_sorted, size=window, mode='nearest')
        x_fit = pl_sorted
        y_fit = me_smoothed
    else:
        x_fit, y_fit = pl, me
    if robust:
        try:
            result = fit_exponential_robust(x_fit, y_fit, loss='huber')
            if result['success']:
                y_pred = exp_decay_model(pl, result['a'], result['b'], result['c'])
                ss_res = np.sum((me - y_pred) ** 2)
                ss_tot = np.sum((me - np.mean(me)) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
                return {
                    'success': True,
                    'model': 'ME = a·exp(-b·PL) + c (robust)',
                    'a': result['a'], 'b': result['b'], 'c': result['c'],
                    'r2': r2,
                    'qualified': r2 >= r2_threshold
                }
        except Exception as e:
            print(f"      稳健拟合失败，回退到普通拟合: {e}")
    try:
        a_init, b_init, c_init = _initial_guess(pl, me)
        bounds = ([0, 1e-6, -np.inf], [np.inf, 50, np.inf])
        popt, _ = curve_fit(exp_decay_model, x_fit, y_fit,
                            p0=[a_init, b_init, c_init],
                            bounds=bounds,
                            method='trf',
                            maxfev=10000)
        a, b, c = popt
        me_fit = exp_decay_model(pl, a, b, c)
        ss_res = np.sum((me - me_fit) ** 2)
        ss_tot = np.sum((me - np.mean(me)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return {
            'success': True,
            'model': 'ME = a·exp(-b·PL) + c',
            'a': a, 'b': b, 'c': c,
            'r2': r2,
            'qualified': r2 >= r2_threshold
        }
    except Exception as e:
        return {'success': False, 'error': str(e), 'qualified': False}


def fit_exponential_reverse(me: np.ndarray, pl: np.ndarray, r2_threshold: float = 0.8,
                            robust: bool = True, smooth: bool = False) -> Dict:
    if len(me) < 5:
        return {'success': False, 'error': '样本数不足', 'qualified': False}
    if robust:
        try:
            result = fit_exponential_robust(me, pl, loss='huber')
            if result['success']:
                y_pred = exp_decay_model(me, result['a'], result['b'], result['c'])
                ss_res = np.sum((pl - y_pred) ** 2)
                ss_tot = np.sum((pl - np.mean(pl)) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
                return {
                    'success': True,
                    'model': 'PL = d·exp(-e·ME) + f (robust)',
                    'd': result['a'], 'e': result['b'], 'f': result['c'],
                    'r2': r2,
                    'qualified': r2 >= r2_threshold
                }
        except Exception as e:
            print(f"      反向稳健拟合失败: {e}")
    try:
        d_init, e_init, f_init = _initial_guess(me, pl)
        bounds = ([0, 1e-6, -np.inf], [np.inf, 50, np.inf])
        popt, _ = curve_fit(exp_decay_model, me, pl,
                            p0=[d_init, e_init, f_init],
                            bounds=bounds,
                            method='trf', maxfev=10000)
        d, e, f = popt
        pl_fit = exp_decay_model(me, d, e, f)
        ss_res = np.sum((pl - pl_fit) ** 2)
        ss_tot = np.sum((pl - np.mean(pl)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return {
            'success': True,
            'model': 'PL = d·exp(-e·ME) + f',
            'd': d, 'e': e, 'f': f,
            'r2': r2,
            'qualified': r2 >= r2_threshold
        }
    except Exception as e:
        return {'success': False, 'error': str(e), 'qualified': False}


def load_fitting_data(pareto_dir: str = './optimization_results',
                      data_dir: str = './preprocessed_data') -> Tuple[np.ndarray, np.ndarray, bool]:
    pareto_path = Path(pareto_dir) / 'pareto_solutions.csv'
    if pareto_path.exists():
        df = pd.read_csv(pareto_path)
        if 'PL' in df.columns and 'ME' in df.columns:
            pl = df['PL'].values
            me = df['ME'].values
            return pl, me, True
    y_clean_path = Path(data_dir) / 'Y_clean.npy'
    if not y_clean_path.exists():
        raise FileNotFoundError(f"未找到 Pareto 解集文件 ({pareto_path}) 或原始清洗数据 ({y_clean_path})")
    y_clean = np.load(y_clean_path)
    pl = y_clean[:, 0]
    me = y_clean[:, 1]
    return pl, me, False


def clean_fitting_data(pl: np.ndarray, me: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    data = np.column_stack([pl, me])
    outlier_indices = detect_outliers_3sigma(data)
    mask = np.ones(len(pl), dtype=bool)
    mask[outlier_indices] = False
    return pl[mask], me[mask], len(outlier_indices)


def plot_pl_me_fitting(pl: np.ndarray, me: np.ndarray, fit_result: Dict,
                       output_dir: Path, filename: str, reverse: bool = False) -> None:
    set_global_seed(42)
    plt.figure(figsize=(10, 6), dpi=100)
    if not reverse:
        plt.scatter(pl, me, c='#2E86AB', s=6, alpha=0.8, edgecolors='black')
        if fit_result['success']:
            a, b, c = fit_result['a'], fit_result['b'], fit_result['c']
            x_line = np.linspace(pl.min(), pl.max(), 300)
            y_line = exp_decay_model(x_line, a, b, c)
            plt.plot(x_line, y_line, 'r-', linewidth=3, label='Fitted curve')
            r2 = fit_result['r2']
            txt = f"ME = {a:.3f}·exp(-{b:.3f}·PL) + {c:.3f}\nR² = {r2:.4f}"
            plt.text(0.95, 0.95, txt, ha='right', va='top', transform=plt.gca().transAxes,
                     bbox=dict(facecolor='white', alpha=0.9), fontsize=11, fontweight='bold')
        plt.xlabel("PL (Absolute Pressure Loss)", fontweight='bold')
        plt.ylabel("ME (Measurement Error)", fontweight='bold')
        plt.title("PL-ME Exponential Fitting Curve (Optimized)", fontweight='bold')
    else:
        plt.scatter(me, pl, c='#2E86AB', s=6, alpha=0.8, edgecolors='black')
        if fit_result['success']:
            d, e, f = fit_result['d'], fit_result['e'], fit_result['f']
            x_line = np.linspace(me.min(), me.max(), 300)
            y_line = exp_decay_model(x_line, d, e, f)
            plt.plot(x_line, y_line, 'r-', linewidth=3)
            txt = f"PL = {d:.3f}·exp(-{e:.3f}·ME) + {f:.3f}\nR² = {fit_result['r2']:.4f}"
            plt.text(0.95, 0.95, txt, ha='right', va='top', transform=plt.gca().transAxes,
                     bbox=dict(facecolor='white', alpha=0.9), fontsize=11, fontweight='bold')
        plt.xlabel("ME (Measurement Error)", fontweight='bold')
        plt.ylabel("PL (Absolute Pressure Loss)", fontweight='bold')
        plt.title("ME-PL Exponential Fitting Curve (Optimized)", fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"      图表已保存: {output_dir / filename}")


def exp_fit_pl_me(pareto_dir: str = './optimization_results',
                  data_dir: str = './preprocessed_data',
                  output_dir: str = './fitting_results',
                  r2_threshold: float = 0.8,
                  clean_outliers: bool = False,
                  robust: bool = True,
                  smooth_data: bool = False,
                  smooth_window: int = 5) -> Dict:
    print("=" * 60)
    print("双目标关联量化: 优化指数拟合（支持稳健模式）")
    print("=" * 60)
    set_global_seed(42)
    print("[1/7] 随机种子已固定为42")
    output_path = Path(output_dir)
    figures_dir = output_path / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    print("[2/7] 正在加载拟合数据...")
    try:
        pl, me, is_pareto = load_fitting_data(pareto_dir, data_dir)
    except FileNotFoundError as e:
        raise RuntimeError(f"数据加载失败: {e}")
    print(f"      数据样本数: {len(pl)}, 来源: {'Pareto前沿' if is_pareto else '原始工况'}")
    print("[3/7] 数据净化（可选）...")
    if clean_outliers:
        if is_pareto:
            print("      警告：Pareto数据不应清洗，已禁用清洗")
            clean_outliers = False
        else:
            pl_clean, me_clean, removed = clean_fitting_data(pl, me)
            print(f"      3σ异常剔除：{removed}个，剩余：{len(pl_clean)}")
            pl, me = pl_clean, me_clean
    else:
        print("      跳过异常剔除 (clean_outliers=False)")
    print("[4/7] 正在执行指数拟合（改进算法）...")
    fit_forward = fit_exponential(pl, me, r2_threshold, robust=robust, smooth=smooth_data, window=smooth_window)
    fit_reverse = fit_exponential_reverse(me, pl, r2_threshold, robust=robust, smooth=smooth_data)
    if fit_forward['success']:
        print(f"      正向拟合 R² = {fit_forward['r2']:.4f} (合格阈值 {r2_threshold})")
        if fit_forward['r2'] < r2_threshold:
            suggestions = []
            if not robust:
                suggestions.append("启用稳健拟合 (--robust)")
            if not smooth_data:
                suggestions.append("启用数据平滑 (--smooth_data)")
            if not clean_outliers and not is_pareto:
                suggestions.append("尝试清洗异常值 (--clean_outliers)")
            if suggestions:
                print(f"      ⚠ 警告：R² 偏低，建议: {' 或 '.join(suggestions)}")
    else:
        print(f"      正向拟合失败: {fit_forward.get('error', '未知')}")
    if fit_reverse['success']:
        print(f"      反向拟合 R² = {fit_reverse['r2']:.4f}")
    else:
        print(f"      反向拟合失败: {fit_reverse.get('error', '未知')}")
    print("[5/7] 正在生成拟合图表...")
    plot_pl_me_fitting(pl, me, fit_forward, figures_dir, 'pl_me_fitting_curve_pl_x_me_y.png', reverse=False)
    plot_pl_me_fitting(pl, me, fit_reverse, figures_dir, 'pl_me_fitting_curve_me_x_pl_y.png', reverse=True)
    print("[6/7] 正在保存拟合结果...")
    forward_params = {
        'model': fit_forward.get('model', 'ME = a·exp(-b·PL) + c'),
        'r2': to_serializable(fit_forward.get('r2', 0.0)),
        'qualified': to_serializable(fit_forward.get('qualified', False)),
        'success': to_serializable(fit_forward.get('success', False)),
        'parameters': to_serializable({
            'a': fit_forward.get('a', 0.0),
            'b': fit_forward.get('b', 0.0),
            'c': fit_forward.get('c', 0.0)
        }) if fit_forward['success'] else {}
    }
    reverse_params = {
        'model': fit_reverse.get('model', 'PL = d·exp(-e·ME) + f'),
        'r2': to_serializable(fit_reverse.get('r2', 0.0)),
        'qualified': to_serializable(fit_reverse.get('qualified', False)),
        'success': to_serializable(fit_reverse.get('success', False)),
        'parameters': to_serializable({
            'd': fit_reverse.get('d', 0.0),
            'e': fit_reverse.get('e', 0.0),
            'f': fit_reverse.get('f', 0.0)
        }) if fit_reverse['success'] else {}
    }
    fitting_params = {
        'forward_fit': forward_params,
        'reverse_fit': reverse_params,
        'data_info': {
            'original_samples': len(pl),
            'clean_outliers_enabled': clean_outliers,
            'is_pareto_source': is_pareto,
            'robust_fitting': robust,
            'data_smoothed': smooth_data,
            'smooth_window': smooth_window if smooth_data else None
        }
    }
    json_path = output_path / 'fitting_parameters.json'
    json_path.write_text(json.dumps(fitting_params, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"      拟合参数已保存: {json_path}")
    pd.DataFrame({'PL': pl, 'ME': me}).to_csv(output_path / 'fitting_data.csv', index=False)
    report_lines = [
        "PL-ME 双目标关联量化报告（优化拟合版）",
        "=======================",
        f"数据来源: {'Pareto前沿' if is_pareto else '原始工况'}",
        f"样本数量: {len(pl)}",
        f"拟合模式: {'稳健(Huber)' if robust else '普通最小二乘'}",
        f"数据平滑: {'是(窗口'+str(smooth_window)+')' if smooth_data else '否'}",
        "",
        "正向拟合结果：",
    ]
    if fit_forward['success']:
        report_lines.append(f"  a = {fit_forward['a']:.4f}")
        report_lines.append(f"  b = {fit_forward['b']:.4f}")
        report_lines.append(f"  c = {fit_forward['c']:.4f}")
        report_lines.append(f"  R² = {fit_forward['r2']:.4f}")
        report_lines.append(f"  合格 (R²≥{r2_threshold}): {'是' if fit_forward['qualified'] else '否'}")
    else:
        report_lines.append(f"  失败: {fit_forward.get('error', '未知')}")
    report_lines.extend(["", "反向拟合结果："])
    if fit_reverse['success']:
        report_lines.append(f"  d = {fit_reverse['d']:.4f}")
        report_lines.append(f"  e = {fit_reverse['e']:.4f}")
        report_lines.append(f"  f = {fit_reverse['f']:.4f}")
        report_lines.append(f"  R² = {fit_reverse['r2']:.4f}")
        report_lines.append(f"  合格: {'是' if fit_reverse['qualified'] else '否'}")
    else:
        report_lines.append(f"  失败: {fit_reverse.get('error', '未知')}")
    with open(output_path / 'fitting_report.txt', 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    print("=" * 60)
    print("✅ 双目标关联量化完成（优化版）")
    print("=" * 60)
    return fitting_params


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="PL-ME 指数拟合工具")
    parser.add_argument("--no-robust", action="store_false", dest="robust",
                        help="禁用稳健拟合（默认启用稳健拟合）")
    parser.add_argument("--smooth_data", action="store_true", help="对数据做移动平均平滑")
    parser.add_argument("--clean_outliers", action="store_true", help="3σ清洗原始数据（仅对非Pareto数据有效）")
    parser.add_argument("--r2_threshold", type=float, default=0.8, help="R²合格阈值")
    parser.add_argument("--window", type=int, default=5, help="平滑窗口大小（自动调整为奇数）")
    parser.set_defaults(robust=True)
    args = parser.parse_args()
    result = exp_fit_pl_me(
        robust=args.robust,
        smooth_data=args.smooth_data,
        smooth_window=args.window,
        clean_outliers=args.clean_outliers,
        r2_threshold=args.r2_threshold
    )
    print(f"\n正向拟合 R² = {result['forward_fit']['r2']:.4f}")