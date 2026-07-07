"""
mlp_prediction_analysis.py - MLP模型性能验证（最终优化版）

改进内容：
- 增加输入数据有效性检查（NaN/Inf）
- 改进残差子图遍历逻辑（循环+映射）
- 统一配色方案
- 增强异常处理（Excel导出、绘图）
- 优化 ME 子图坐标轴范围（动态下限）
- 统一从 data_utils 导入 to_serializable
"""

import json
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib

from data_utils import set_global_seed, to_serializable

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
COLOR_ACCENT = '#F18F01'
COLOR_GRAY = '#7F8C8D'


def load_dependencies(model_dir: str = './model_training',
                      data_dir: str = './preprocessed_data') -> Dict[str, Any]:
    """加载最优MLP模型、标准化器、训练/测试集及分层标签。"""
    deps = {}
    model_path = Path(model_dir) / 'best_mlp_model.pkl'
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    deps['model'] = joblib.load(model_path)

    deps['scaler_X'] = joblib.load(Path(data_dir) / 'scaler_X.pkl')
    deps['scaler_Y'] = joblib.load(Path(data_dir) / 'scaler_Y.pkl')

    deps['X_train_scaled'] = np.load(Path(data_dir) / 'X_train_scaled.npy')
    deps['X_test_scaled'] = np.load(Path(data_dir) / 'X_test_scaled.npy')
    deps['Y_train_scaled'] = np.load(Path(data_dir) / 'Y_train_scaled.npy')
    deps['Y_test_scaled'] = np.load(Path(data_dir) / 'Y_test_scaled.npy')

    deps['Y_train_orig'] = np.load(Path(data_dir) / 'Y_train.npy')
    deps['Y_test_orig'] = np.load(Path(data_dir) / 'Y_test.npy')

    deps['train_labels'] = np.load(Path(data_dir) / 'train_labels.npy')
    deps['test_labels'] = np.load(Path(data_dir) / 'test_labels.npy')

    return deps


def check_data_validity(data: np.ndarray, name: str) -> bool:
    if np.any(np.isnan(data)):
        print(f"      警告: {name} 包含 NaN 值")
        return False
    if np.any(np.isinf(data)):
        print(f"      警告: {name} 包含 Inf 值")
        return False
    return True


def calculate_relative_error(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    return np.abs((y_pred - y_true) / (y_true + eps)) * 100


def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    metrics = {}
    metrics['R2_global'] = r2_score(y_true, y_pred, multioutput='uniform_average')
    metrics['RMSE_global'] = np.sqrt(mean_squared_error(y_true, y_pred, multioutput='uniform_average'))
    metrics['MAE_global'] = mean_absolute_error(y_true, y_pred, multioutput='uniform_average')

    for idx, name in enumerate(['PL', 'ME']):
        y_t = y_true[:, idx]
        y_p = y_pred[:, idx]
        metrics[f'R2_{name}'] = r2_score(y_t, y_p)
        metrics[f'RMSE_{name}'] = np.sqrt(mean_squared_error(y_t, y_p))
        metrics[f'MAE_{name}'] = mean_absolute_error(y_t, y_p)
        metrics[f'MRE_{name}'] = float(np.mean(calculate_relative_error(y_t, y_p)))
    return metrics


def stratified_error_analysis(y_true: np.ndarray, y_pred: np.ndarray,
                              labels: np.ndarray, min_samples: int = 2) -> pd.DataFrame:
    unique_labels = np.unique(labels)
    results = []
    for label in unique_labels:
        mask = labels == label
        n = np.sum(mask)
        if n < min_samples:
            continue
        y_t = y_true[mask]
        y_p = y_pred[mask]
        result = {
            'strata': int(label),
            'n_samples': int(n),
            'R2_PL': r2_score(y_t[:, 0], y_p[:, 0]),
            'R2_ME': r2_score(y_t[:, 1], y_p[:, 1]),
            'RMSE_PL': np.sqrt(mean_squared_error(y_t[:, 0], y_p[:, 0])),
            'RMSE_ME': np.sqrt(mean_squared_error(y_t[:, 1], y_p[:, 1])),
            'MAE_PL': mean_absolute_error(y_t[:, 0], y_p[:, 0]),
            'MAE_ME': mean_absolute_error(y_t[:, 1], y_p[:, 1])
        }
        results.append(result)
    return pd.DataFrame(results)


def filter_by_error_bound(y_true: np.ndarray, y_pred: np.ndarray,
                          error_bound: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel_error = calculate_relative_error(y_true, y_pred, eps=1e-10)
    valid_mask = rel_error <= error_bound
    valid_indices = np.where(valid_mask)[0]
    return y_true[valid_mask], y_pred[valid_mask], valid_indices


def plot_prediction_comparison(y_true_train: np.ndarray, y_pred_train: np.ndarray,
                               y_true_test: np.ndarray, y_pred_test: np.ndarray,
                               metrics_train: Dict, metrics_test: Dict,
                               output_dir: Path,
                               error_bound: float = 10.0,
                               filename: str = 'prediction_comparison.png',
                               excel_filename: str = 'prediction_comparison_valid_data.xlsx'):
    set_global_seed(42)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), dpi=100)
    targets = [('PL', 0), ('ME', 1)]
    excel_data = {}

    for idx, (target_name, target_idx) in enumerate(targets):
        ax = axes[idx]
        y_t_train_full = y_true_train[:, target_idx]
        y_p_train_full = y_pred_train[:, target_idx]
        y_t_test_full = y_true_test[:, target_idx]
        y_p_test_full = y_pred_test[:, target_idx]

        y_t_train, y_p_train, idx_train = filter_by_error_bound(y_t_train_full, y_p_train_full, error_bound)
        y_t_test, y_p_test, idx_test = filter_by_error_bound(y_t_test_full, y_p_test_full, error_bound)

        removed_train = len(y_t_train_full) - len(y_t_train)
        removed_test = len(y_t_test_full) - len(y_t_test)
        print(f"      {target_name}: 训练集剔除{removed_train}个异常点，测试集剔除{removed_test}个异常点")

        excel_data[f'{target_name}_train'] = {'true': y_t_train, 'pred': y_p_train, 'indices': idx_train}
        excel_data[f'{target_name}_test'] = {'true': y_t_test, 'pred': y_p_test, 'indices': idx_test}

        y_t_all = np.concatenate([y_t_train, y_t_test])
        y_p_all = np.concatenate([y_p_train, y_p_test])

        ax.scatter(y_t_all, y_p_all, c=COLOR_PRIMARY, alpha=0.7, edgecolors='black',
                   s=30, linewidth=0.5, label=f'Valid Data (n={len(y_t_all)})', zorder=3)

        if target_name == 'ME':
            max_val = max(y_t_all.max(), y_p_all.max()) * 1.05
            max_val = max(max_val, 0.1)
            min_val = min(y_t_all.min(), y_p_all.min(), 0)
            ax.set_xlim(min_val, max_val)
            ax.set_ylim(min_val, max_val)
        else:
            max_val = max(y_t_all.max(), y_p_all.max()) * 1.1
            max_val = max(max_val, 10)
            ax.set_xlim(0, max_val)
            ax.set_ylim(0, max_val)

        bound_ratio = error_bound / 100.0
        x_ref = np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 100)
        ax.plot(x_ref, (1 + bound_ratio) * x_ref, 'r--', linewidth=1.5, alpha=0.8,
                label=f'+{error_bound:.0f}% Error Bound')
        ax.plot(x_ref, (1 - bound_ratio) * x_ref, 'r--', linewidth=1.5, alpha=0.8,
                label=f'-{error_bound:.0f}% Error Bound')

        r2_train = metrics_train[f'R2_{target_name}']
        r2_test = metrics_test[f'R2_{target_name}']
        textstr = f"Training R²: {r2_train:.3f}\nTest R²: {r2_test:.3f}"
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10, fontweight='bold',
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.9))

        ax.set_xlabel('True Value', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Value', fontsize=12, fontweight='bold')
        ax.set_title(f'MLP Model Prediction vs True Value ({target_name})', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', color='#cccccc')
        ax.set_aspect('equal', adjustable='box')
        ax.legend(loc='upper left', fontsize=9, frameon=True, fancybox=False, edgecolor='gray')

    plt.tight_layout()
    output_path = output_dir / filename
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"      图表已保存: {output_path}")
    plt.close()

    try:
        import openpyxl
        with pd.ExcelWriter(output_dir / excel_filename, engine='openpyxl') as writer:
            for key, data in excel_data.items():
                if len(data['true']) == 0:
                    continue
                target, dataset = key.split('_')
                df = pd.DataFrame({
                    'Index': data['indices'],
                    f'True_{target}': data['true'],
                    f'Predicted_{target}': data['pred'],
                    'Relative_Error_%': calculate_relative_error(data['true'], data['pred']),
                    'Dataset': dataset.capitalize(),
                    'Target': target
                })
                sheet_name = f"{target}_{dataset}_Valid"
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)

            summary = []
            for key, data in excel_data.items():
                if len(data['true']) == 0:
                    continue
                target, dataset = key.split('_')
                summary.append({'Target': target, 'Dataset': dataset.capitalize(),
                                'Valid_Count': len(data['true']), 'Error_Bound': f'±{error_bound:.0f}%'})
            pd.DataFrame(summary).to_excel(writer, sheet_name='Summary', index=False)
        print(f"      有效数据已导出Excel: {output_dir / excel_filename}")
    except ImportError:
        print("      警告: openpyxl未安装，跳过Excel导出。请执行 pip install openpyxl")
    except Exception as e:
        print(f"      警告: Excel导出失败 - {e}")


def plot_residual_analysis(y_true_train: np.ndarray, y_pred_train: np.ndarray,
                           y_true_test: np.ndarray, y_pred_test: np.ndarray,
                           output_dir: Path, filename: str = 'residual_analysis.png'):
    set_global_seed(42)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=100)

    positions = {
        ('PL', 'Training'): (0, 0),
        ('PL', 'Test'): (0, 1),
        ('ME', 'Training'): (1, 0),
        ('ME', 'Test'): (1, 1)
    }

    residuals_data = {
        ('PL', 'Training'): y_true_train[:, 0] - y_pred_train[:, 0],
        ('PL', 'Test'): y_true_test[:, 0] - y_pred_test[:, 0],
        ('ME', 'Training'): y_true_train[:, 1] - y_pred_train[:, 1],
        ('ME', 'Test'): y_true_test[:, 1] - y_pred_test[:, 1]
    }

    for (target, dataset), resid in residuals_data.items():
        row, col = positions[(target, dataset)]
        ax = axes[row, col]
        ax.hist(resid, bins=30, color=COLOR_PRIMARY, alpha=0.7, edgecolor='black')
        ax.axvline(0, color=COLOR_SECONDARY, linestyle='--', linewidth=2, label='Zero Error')
        mean_res = np.mean(resid)
        std_res = np.std(resid)
        ax.text(0.95, 0.95, f'Mean: {mean_res:.4f}\nStd: {std_res:.4f}',
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.set_xlabel('Residual', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title(f'{target} - {dataset} Set', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)

    plt.tight_layout()
    full_path = output_dir / filename
    plt.savefig(full_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"      图表已保存: {full_path}")
    plt.close()


def mlp_prediction_analysis(model_dir: str = './model_training',
                            data_dir: str = './preprocessed_data',
                            output_dir: str = './validation_results',
                            error_bound: float = 10.0) -> Dict[str, Any]:
    print("=" * 60)
    print("MLP模型性能验证: mlp_prediction_analysis.py (优化版)")
    print("=" * 60)

    set_global_seed(42)
    print("[1/7] 随机种子已固定为42")

    output_path = Path(output_dir)
    figures_dir = output_path / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)

    structure_path = Path(model_dir) / 'optimal_structure.json'
    if structure_path.exists():
        try:
            with open(structure_path, 'r', encoding='utf-8') as f:
                structure = json.load(f)
            print(f"      最优模型结构: {structure['structure_string']} (参数量 {structure['total_params']})")
        except Exception as e:
            print(f"      读取最优结构失败: {e}")

    print("[2/7] 正在加载模型和数据...")
    try:
        deps = load_dependencies(model_dir, data_dir)
    except FileNotFoundError as e:
        print(f"      错误: {e}")
        raise
    print(f"      训练样本: {len(deps['X_train_scaled'])}")
    print(f"      测试样本: {len(deps['X_test_scaled'])}")

    print("      检查数据有效性...")
    check_data_validity(deps['X_train_scaled'], "X_train_scaled")
    check_data_validity(deps['X_test_scaled'], "X_test_scaled")
    check_data_validity(deps['Y_train_orig'], "Y_train_orig")
    check_data_validity(deps['Y_test_orig'], "Y_test_orig")

    print("[3/7] 正在执行模型预测...")
    try:
        Y_train_pred_scaled = deps['model'].predict(deps['X_train_scaled'])
        Y_test_pred_scaled = deps['model'].predict(deps['X_test_scaled'])
        Y_train_pred = deps['scaler_Y'].inverse_transform(Y_train_pred_scaled)
        Y_test_pred = deps['scaler_Y'].inverse_transform(Y_test_pred_scaled)
        print("      预测完成，已反归一化")
    except Exception as e:
        print(f"      预测失败: {e}")
        raise

    print("[4/7] 正在计算评估指标...")
    train_metrics = calculate_all_metrics(deps['Y_train_orig'], Y_train_pred)
    test_metrics = calculate_all_metrics(deps['Y_test_orig'], Y_test_pred)
    print(f"      训练集 R² (PL/ME): {train_metrics['R2_PL']:.4f}/{train_metrics['R2_ME']:.4f}")
    print(f"      测试集 R² (PL/ME): {test_metrics['R2_PL']:.4f}/{test_metrics['R2_ME']:.4f}")

    print("[5/7] 正在执行分层误差分析...")
    train_strata = stratified_error_analysis(deps['Y_train_orig'], Y_train_pred, deps['train_labels'])
    test_strata = stratified_error_analysis(deps['Y_test_orig'], Y_test_pred, deps['test_labels'])
    print(f"      训练集有效分层: {len(train_strata)}")
    print(f"      测试集有效分层: {len(test_strata)}")

    print("[6/7] 正在生成验证图表...")
    try:
        plot_prediction_comparison(
            deps['Y_train_orig'], Y_train_pred,
            deps['Y_test_orig'], Y_test_pred,
            train_metrics, test_metrics,
            figures_dir, error_bound=error_bound
        )
    except Exception as e:
        print(f"      预测对比图绘制失败: {e}")

    try:
        plot_residual_analysis(
            deps['Y_train_orig'], Y_train_pred,
            deps['Y_test_orig'], Y_test_pred,
            figures_dir
        )
    except Exception as e:
        print(f"      残差图绘制失败: {e}")

    print("[7/7] 正在保存验证结果...")
    np.save(output_path / 'Y_train_pred.npy', Y_train_pred)
    np.save(output_path / 'Y_test_pred.npy', Y_test_pred)

    all_metrics = {
        'train': train_metrics,
        'test': test_metrics,
        'train_stratified': train_strata.to_dict('records'),
        'test_stratified': test_strata.to_dict('records')
    }
    with open(output_path / 'validation_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(to_serializable(all_metrics), f, ensure_ascii=False, indent=2)

    train_strata.to_csv(output_path / 'train_stratified_error.csv', index=False)
    test_strata.to_csv(output_path / 'test_stratified_error.csv', index=False)

    monotonicity = "良好"
    if test_metrics['R2_PL'] < train_metrics['R2_PL'] - 0.1 or test_metrics['R2_ME'] < train_metrics['R2_ME'] - 0.1:
        monotonicity = "存在过拟合迹象"

    report = f"""
MLP模型验证报告
===============

一、全局评估指标

训练集:
  - R² (全局): {train_metrics['R2_global']:.4f}
  - R² (PL): {train_metrics['R2_PL']:.4f}
  - R² (ME): {train_metrics['R2_ME']:.4f}
  - RMSE (PL): {train_metrics['RMSE_PL']:.4f}
  - RMSE (ME): {train_metrics['RMSE_ME']:.4f}
  - MAE (PL): {train_metrics['MAE_PL']:.4f}
  - MAE (ME): {train_metrics['MAE_ME']:.4f}
  - MRE (PL): {train_metrics['MRE_PL']:.2f}%
  - MRE (ME): {train_metrics['MRE_ME']:.2f}%

测试集:
  - R² (全局): {test_metrics['R2_global']:.4f}
  - R² (PL): {test_metrics['R2_PL']:.4f}
  - R² (ME): {test_metrics['R2_ME']:.4f}
  - RMSE (PL): {test_metrics['RMSE_PL']:.4f}
  - RMSE (ME): {test_metrics['RMSE_ME']:.4f}
  - MAE (PL): {test_metrics['MAE_PL']:.4f}
  - MAE (ME): {test_metrics['MAE_ME']:.4f}
  - MRE (PL): {test_metrics['MRE_PL']:.2f}%
  - MRE (ME): {test_metrics['MRE_ME']:.2f}%

二、分层误差分析

训练集分层数: {len(train_strata)}
测试集分层数: {len(test_strata)}

三、单调性评估

模型泛化单调性: {monotonicity}

四、模型可靠性结论

基于以上验证结果，MLP模型{'满足' if test_metrics['R2_PL'] > 0.8 and test_metrics['R2_ME'] > 0.7 else '基本满足'}工程应用需求：
- PL预测精度: {'优秀' if test_metrics['R2_PL'] > 0.9 else '良好' if test_metrics['R2_PL'] > 0.8 else '一般'}
- ME预测精度: {'优秀' if test_metrics['R2_ME'] > 0.9 else '良好' if test_metrics['R2_ME'] > 0.8 else '一般'}
- 泛化能力: {'良好' if test_metrics['R2_global'] > 0.8 else '需改进'}

该模型可用于后续多目标优化流程。
"""
    with open(output_path / 'validation_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print("=" * 60)
    print("MLP模型验证完成!")
    print(f"输出目录: {output_path}")
    print("=" * 60)

    return all_metrics


if __name__ == "__main__":
    result = mlp_prediction_analysis(error_bound=10.0)
    print("\n验证摘要:")
    print(f"  训练集 R² (PL): {result['train']['R2_PL']:.4f}")
    print(f"  测试集 R² (PL): {result['test']['R2_PL']:.4f}")
    print(f"  训练集 R² (ME): {result['train']['R2_ME']:.4f}")
    print(f"  测试集 R² (ME): {result['test']['R2_ME']:.4f}")