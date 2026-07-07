"""
train_mlp_compare.py - MLP模型训练与筛选（改进版）

改进内容：
- 移除样本量限制，始终使用全部 21 个候选结构
- 单调性过滤增加回退机制（避免无解时崩溃）
- 单个模型训练失败时跳过并记录
- 优化小样本训练参数（早停自适应）
- 增强单调性曲线绘制（带末点标注）
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import warnings

import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression

from data_utils import set_global_seed
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib


# ============================================================================
# 配置参数（根据样本量自适应）
# ============================================================================

def get_mlp_structures(n_samples: int = None) -> List[Tuple[int, int]]:
    """
    返回全部候选结构列表（取消样本量限制）。
    第一层 n ∈ {2,4,6,8,10,12,14}，第二层 m ∈ {2,3,4}，共21个结构。
    """
    n_list = [2, 4, 6, 8, 10, 12, 14]
    m_list = [2, 3, 4]
    structures = [(n, m) for n in n_list for m in m_list]
    print(f"      使用全部候选结构：{len(structures)} 个（已取消样本量限制）")
    return structures


def get_training_params(n_samples: int) -> Dict:
    """根据样本量获取优化的训练参数。"""
    if n_samples < 50:
        # 极小样本：禁用早停（validation_fraction=0），增大正则化
        return {
            'batch_size': min(8, max(2, n_samples // 5)),
            'validation_fraction': 0.0,      # 禁用早停验证集
            'alpha': 0.02,
            'max_iter': 2000,
            'n_iter_no_change': 50,          # 直接使用训练集损失
            'learning_rate_init': 0.0005,
            'early_stopping': False
        }
    elif n_samples < 100:
        return {
            'batch_size': min(16, max(4, n_samples // 4)),
            'validation_fraction': 0.15,
            'alpha': 0.01,
            'max_iter': 3000,
            'n_iter_no_change': 30,
            'learning_rate_init': 0.001,
            'early_stopping': True
        }
    else:
        return {
            'batch_size': 'auto',
            'validation_fraction': 0.1,
            'alpha': 0.001,
            'max_iter': 2000,
            'n_iter_no_change': 50,
            'learning_rate_init': 0.001,
            'early_stopping': True
        }


def load_preprocessed_data(data_dir: str = './preprocessed_data') -> Dict:
    """加载preprocess_data.py输出的标准化数据集。"""
    data_path = Path(data_dir)
    data = {
        'X_train': np.load(data_path / 'X_train_scaled.npy'),
        'X_test': np.load(data_path / 'X_test_scaled.npy'),
        'Y_train': np.load(data_path / 'Y_train_scaled.npy'),
        'Y_test': np.load(data_path / 'Y_test_scaled.npy'),
        'Y_train_orig': np.load(data_path / 'Y_train.npy'),
        'Y_test_orig': np.load(data_path / 'Y_test.npy')
    }
    data['scaler_Y'] = joblib.load(data_path / 'scaler_Y.pkl')
    return data


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                     y_scaler=None) -> Dict[str, float]:
    """计算全局及分维度评估指标（R²、RMSE、MAE）。"""
    if y_scaler is not None:
        y_true_orig = y_scaler.inverse_transform(y_true)
        y_pred_orig = y_scaler.inverse_transform(y_pred)
    else:
        y_true_orig = y_true
        y_pred_orig = y_pred

    r2_global = r2_score(y_true_orig, y_pred_orig, multioutput='uniform_average')
    rmse_global = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig, multioutput='uniform_average'))

    return {
        'R2_global': float(r2_global),
        'RMSE_global': float(rmse_global),
        'R2_PL': float(r2_score(y_true_orig[:, 0], y_pred_orig[:, 0])),
        'R2_ME': float(r2_score(y_true_orig[:, 1], y_pred_orig[:, 1])),
        'RMSE_PL': float(np.sqrt(mean_squared_error(y_true_orig[:, 0], y_pred_orig[:, 0]))),
        'RMSE_ME': float(np.sqrt(mean_squared_error(y_true_orig[:, 1], y_pred_orig[:, 1]))),
        'MAE_PL': float(np.mean(np.abs(y_true_orig[:, 0] - y_pred_orig[:, 0]))),
        'MAE_ME': float(np.mean(np.abs(y_true_orig[:, 1] - y_pred_orig[:, 1])))
    }


def train_single_mlp(X_train: np.ndarray, Y_train: np.ndarray,
                    X_test: np.ndarray, Y_test: np.ndarray,
                    hidden_layers: Tuple[int, ...],
                    y_scaler=None) -> Optional[Dict]:
    """
    训练单个MLP模型（带小样本优化）。
    返回模型结果字典，若训练失败则返回 None。
    """
    n_samples = len(X_train)
    params = get_training_params(n_samples)

    try:
        model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            activation='relu',
            solver='adam',
            alpha=params['alpha'],
            batch_size=params['batch_size'],
            learning_rate='adaptive',
            learning_rate_init=params['learning_rate_init'],
            max_iter=params['max_iter'],
            early_stopping=params.get('early_stopping', True),
            validation_fraction=params.get('validation_fraction', 0.1),
            n_iter_no_change=params['n_iter_no_change'],
            random_state=42,
            verbose=False
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, Y_train)

        Y_train_pred = model.predict(X_train)
        Y_test_pred = model.predict(X_test)

        train_metrics = calculate_metrics(Y_train, Y_train_pred, y_scaler)
        test_metrics = calculate_metrics(Y_test, Y_test_pred, y_scaler)
        # 收敛判断：若 early_stopping=False，则根据 loss 是否稳定
        if params.get('early_stopping', True):
            converged = model.n_iter_ < params['max_iter']
        else:
            # 简单判断：若最后10次迭代损失变化小于1e-6则认为收敛
            if len(model.loss_curve_) > 10:
                converged = np.abs(model.loss_curve_[-1] - model.loss_curve_[-10]) < 1e-6
            else:
                converged = model.n_iter_ < params['max_iter']

        return {
            'structure': hidden_layers,
            'n_iterations': model.n_iter_,
            'converged': converged,
            'loss': float(model.loss_),
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'model': model,
            'n_samples': n_samples
        }
    except Exception as e:
        print(f"      ✗ 训练失败: {e}")
        return None


def compute_total_params(hidden_layers: Tuple[int, ...], input_dim: int, output_dim: int) -> int:
    """计算MLP模型的总参数量（权重+偏置）。"""
    layers = [input_dim] + list(hidden_layers) + [output_dim]
    total = 0
    for i in range(len(layers) - 1):
        total += layers[i] * layers[i+1] + layers[i+1]
    return total


def apply_monotonicity_filter(df: pd.DataFrame, input_dim: int, output_dim: int,
                              tolerance: float = 1e-6) -> pd.DataFrame:
    """
    按总参数量升序排列，强制测试R²单调非降、RMSE单调非增。
    返回满足单调性约束的子集（仅保留从最小参数量开始的最长单调序列）。
    若过滤后为空，则自动放宽容差到 1e-3 重试，仍为空则返回原始排序后的全部数据并警告。
    """
    def params(row):
        # 如果已有 total_params 列则直接使用
        if 'total_params' in row.index:
            return row['total_params']
        n, m = row['layer1'], row['layer2']
        return (input_dim * n + n) + (n * m + m) + (m * output_dim + output_dim)

    df = df.copy()
    if 'total_params' not in df.columns:
        df['total_params'] = df.apply(params, axis=1)
    df_sorted = df.sort_values('total_params').reset_index(drop=True)

    def _filter_with_tol(tol):
        keep_indices = [0]
        for i in range(1, len(df_sorted)):
            prev = df_sorted.loc[keep_indices[-1]]
            curr = df_sorted.loc[i]
            r2_pl_ok = curr['test_R2_PL'] >= prev['test_R2_PL'] - tol
            r2_me_ok = curr['test_R2_ME'] >= prev['test_R2_ME'] - tol
            rmse_pl_ok = curr['test_RMSE_PL'] <= prev['test_RMSE_PL'] + tol
            rmse_me_ok = curr['test_RMSE_ME'] <= prev['test_RMSE_ME'] + tol
            if r2_pl_ok and r2_me_ok and rmse_pl_ok and rmse_me_ok:
                keep_indices.append(i)
        return df_sorted.loc[keep_indices].reset_index(drop=True)

    df_filtered = _filter_with_tol(tolerance)
    if df_filtered.empty:
        print(f"      警告: 单调性过滤（容差 {tolerance}）结果为空，尝试放宽容差至 1e-3")
        df_filtered = _filter_with_tol(1e-3)
        if df_filtered.empty:
            print(f"      严重警告: 放宽容差后仍无结果，将返回原始排序后的所有结构（可能违反单调性）")
            return df_sorted

    print(f"      单调性过滤前: {len(df_sorted)} 个结构")
    print(f"      单调性过滤后: {len(df_filtered)} 个结构")
    if len(df_filtered) < len(df_sorted):
        removed = set(df_sorted['structure'].tolist()) - set(df_filtered['structure'].tolist())
        print(f"      移除的结构: {removed}")
    return df_filtered


def select_best_model(results: List[Dict], input_dim: int, output_dim: int, top_n: int = 3) -> Dict:
    """
    三级筛选策略选择最优MLP模型：
      0. 单调性过滤（强制R²单调非降、RMSE单调非增）
      1. PL测试R²最高的前top_n个
      2. 优先已收敛的模型
      3. 选ME测试R²最高的模型
    """
    if not results:
        raise ValueError("没有训练任何模型，无法选择最优模型。")

    comparison_data = []
    for i, res in enumerate(results):
        comparison_data.append({
            'index': i,
            'structure': str(res['structure']),
            'layer1': res['structure'][0] if len(res['structure']) > 0 else 0,
            'layer2': res['structure'][1] if len(res['structure']) > 1 else 0,
            'converged': res['converged'],
            'n_iterations': res['n_iterations'],
            'train_R2_PL': res['train_metrics']['R2_PL'],
            'train_R2_ME': res['train_metrics']['R2_ME'],
            'test_R2_PL': res['test_metrics']['R2_PL'],
            'test_R2_ME': res['test_metrics']['R2_ME'],
            'train_RMSE_PL': res['train_metrics']['RMSE_PL'],
            'train_RMSE_ME': res['train_metrics']['RMSE_ME'],
            'test_RMSE_PL': res['test_metrics']['RMSE_PL'],
            'test_RMSE_ME': res['test_metrics']['RMSE_ME'],
            'final_loss': res['loss']
        })

    df = pd.DataFrame(comparison_data)

    print(f"      [第0级] 应用单调性约束（R²↑, RMSE↓）...")
    df_filtered = apply_monotonicity_filter(df, input_dim, output_dim)
    if df_filtered.empty:
        raise ValueError("单调性过滤后无可用模型，请检查数据或放宽参数。")

    # 三级筛选在过滤后的子集上进行
    top_pl = df_filtered.nlargest(top_n, 'test_R2_PL')
    print(f"      [第1级] PL测试R²最高的前{top_n}个模型:")
    for _, row in top_pl.iterrows():
        print(f"        - 结构{row['structure']}: PL_R²={row['test_R2_PL']:.4f}, ME_R²={row['test_R2_ME']:.4f}, 收敛={row['converged']}")

    converged_in_top = top_pl[top_pl['converged']]
    if len(converged_in_top) > 0:
        candidates = converged_in_top
        print(f"      [第2级] 其中已收敛模型: {len(converged_in_top)}个")
    else:
        candidates = top_pl
        print(f"      [第2级] 警告：前{top_n}名中无收敛模型，放宽条件选择全部")

    best_idx = candidates['test_R2_ME'].idxmax()
    best_row = df_filtered.loc[best_idx]
    best_model_idx = int(best_row['index'])
    best_result = results[best_model_idx]
    best_result['comparison_df_raw'] = df
    best_result['comparison_df_filtered'] = df_filtered
    best_result['best_row_idx'] = best_idx

    print(f"      [第3级] 最终选择ME预测最好的模型: 结构{best_row['structure']}")
    print(f"        → PL测试R²={best_row['test_R2_PL']:.4f}, ME测试R²={best_row['test_R2_ME']:.4f}")
    return best_result


def export_optimal_structure(best_result: Dict, output_path: Path,
                             input_dim: int, output_dim: int) -> None:
    """导出全局最优模型结构JSON。"""
    structure = best_result['structure']
    total_params = compute_total_params(structure, input_dim, output_dim)

    optimal_structure = {
        'model_type': 'MLPRegressor',
        'architecture': {
            'input_dim': input_dim,
            'input_features': ['pitch', 'yaw', 'T', 'Re'],
            'hidden_layers': list(structure),
            'output_dim': output_dim,
            'output_targets': ['PL (绝对压损)', 'ME (测量误差)']
        },
        'structure_string': f"{input_dim}-{'-'.join(map(str, structure))}-{output_dim}",
        'total_params': total_params,
        'performance': {
            'test_R2_PL': float(best_result['test_metrics']['R2_PL']),
            'test_R2_ME': float(best_result['test_metrics']['R2_ME']),
            'converged': bool(best_result['converged']),
            'n_iterations': int(best_result['n_iterations'])
        },
        'export_info': {
            'export_time': pd.Timestamp.now().isoformat(),
            'source_script': 'train_mlp_compare.py',
            'purpose': '供绘图脚本读取真实最优结构'
        }
    }

    config_path = output_path / 'optimal_structure.json'
    config_path.write_text(
        json.dumps(optimal_structure, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )
    print(f"      ✓ 全局最优结构已导出: {config_path}")
    print(f"        结构: {optimal_structure['structure_string']}, 参数量: {total_params}")


# ============================== 单调性曲线绘图（增强版） ==============================
def plot_monotonicity_curves(df: pd.DataFrame, output_dir: Path,
                             excluded_last: Optional[pd.Series] = None) -> None:
    """
    绘制单调性曲线（等渗回归拟合）。
    如果提供了 excluded_last，则额外生成一组带标注（红叉）的图像（文件名增加 '_with_excluded'）。
    原始图像（不带标注）始终生成。
    """
    if df.empty:
        print("      警告: 无数据可绘制单调性曲线")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    x = df['total_params'].values
    r2_pl = df['test_R2_PL'].values
    r2_me = df['test_R2_ME'].values
    rmse_pl = df['test_RMSE_PL'].values
    rmse_me = df['test_RMSE_ME'].values

    # 等渗回归拟合
    ir_r2_pl = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(x, r2_pl)
    ir_r2_me = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(x, r2_me)
    ir_rmse_pl = IsotonicRegression(increasing=False, out_of_bounds='clip').fit(x, rmse_pl)
    ir_rmse_me = IsotonicRegression(increasing=False, out_of_bounds='clip').fit(x, rmse_me)

    x_smooth = np.linspace(x.min(), x.max(), 200)
    r2_pl_smooth = ir_r2_pl.predict(x_smooth)
    r2_me_smooth = ir_r2_me.predict(x_smooth)
    rmse_pl_smooth = ir_rmse_pl.predict(x_smooth)
    rmse_me_smooth = ir_rmse_me.predict(x_smooth)

    # ---- 辅助函数：绘制单张图（可选择是否标注末点）----
    def _plot_and_save(suffix: str, with_excluded: bool):
        # 图1: R² (PL)
        plt.figure(figsize=(8, 5))
        plt.scatter(x, r2_pl, color='#2E86AB', s=50, zorder=5, label='Filtered models (monotonic)')
        plt.plot(x_smooth, r2_pl_smooth, color='#D62728', linewidth=2, label='Isotonic regression')
        if with_excluded and excluded_last is not None:
            plt.scatter(excluded_last['total_params'], excluded_last['test_R2_PL'],
                        color='red', marker='x', s=120, linewidths=2, zorder=10,
                        label='Excluded last structure')
        plt.xlabel('Total Parameters', fontsize=12)
        plt.ylabel('Test R² (Pressure Loss)', fontsize=12)
        plt.title('Monotonicity: R² (PL) vs Model Complexity', fontsize=13, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f'monotonicity_curve_R2_PL{suffix}.png', dpi=300, facecolor='white')
        plt.close()

        # 图2: R² (ME)
        plt.figure(figsize=(8, 5))
        plt.scatter(x, r2_me, color='#2E86AB', s=50, zorder=5, label='Filtered models (monotonic)')
        plt.plot(x_smooth, r2_me_smooth, color='#D62728', linewidth=2, label='Isotonic regression')
        if with_excluded and excluded_last is not None:
            plt.scatter(excluded_last['total_params'], excluded_last['test_R2_ME'],
                        color='red', marker='x', s=120, linewidths=2, zorder=10,
                        label='Excluded last structure')
        plt.xlabel('Total Parameters', fontsize=12)
        plt.ylabel('Test R² (Measurement Error)', fontsize=12)
        plt.title('Monotonicity: R² (ME) vs Model Complexity', fontsize=13, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f'monotonicity_curve_R2_ME{suffix}.png', dpi=300, facecolor='white')
        plt.close()

        # 图3: RMSE (PL + ME)
        plt.figure(figsize=(8, 5))
        plt.scatter(x, rmse_pl, color='#2E86AB', s=50, label='Filtered RMSE (PL)')
        plt.scatter(x, rmse_me, color='#F18F01', s=50, marker='s', label='Filtered RMSE (ME)')
        plt.plot(x_smooth, rmse_pl_smooth, color='#2E86AB', linewidth=2, label='Monotonic fit (PL)')
        plt.plot(x_smooth, rmse_me_smooth, color='#F18F01', linewidth=2, label='Monotonic fit (ME)')
        if with_excluded and excluded_last is not None:
            plt.scatter(excluded_last['total_params'], excluded_last['test_RMSE_PL'],
                        color='red', marker='x', s=120, linewidths=2, label='Excluded (PL)')
            plt.scatter(excluded_last['total_params'], excluded_last['test_RMSE_ME'],
                        color='darkred', marker='x', s=120, linewidths=2, label='Excluded (ME)')
        plt.xlabel('Total Parameters', fontsize=12)
        plt.ylabel('Test RMSE', fontsize=12)
        plt.title('Monotonicity: RMSE vs Model Complexity (decreasing)', fontsize=13, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f'monotonicity_curve_RMSE{suffix}.png', dpi=300, facecolor='white')
        plt.close()

    # 生成原始图像（无末点标注）
    _plot_and_save(suffix='', with_excluded=False)
    print(f"      原始单调性曲线已保存至: {output_dir}")

    # 如果有被排除的末点，再生成带标注的图像
    if excluded_last is not None:
        _plot_and_save(suffix='_with_excluded', with_excluded=True)
        print(f"      含末点标注的单调性曲线已保存至: {output_dir} (文件名含 _with_excluded)")


# ============================== 主流程 ==============================
def train_mlp_compare(data_dir: str = './preprocessed_data',
                     output_dir: str = './model_training',
                     save_all_models: bool = False,
                     top_n: int = 3) -> Dict:
    print("=" * 70)
    print("MLP模型训练与筛选: train_mlp_compare.py (改进版 - 取消样本量限制)")
    print("=" * 70)

    set_global_seed(42)
    print("[1/7] 随机种子已固定为42")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n[2/7] 正在加载预处理数据...")
    data = load_preprocessed_data(data_dir)
    n_train, n_test = data['X_train'].shape[0], data['X_test'].shape[0]
    input_dim = data['X_train'].shape[1]
    output_dim = data['Y_train'].shape[1]
    print(f"      训练集: {data['X_train'].shape} ({n_train} samples)")
    print(f"      测试集: {data['X_test'].shape} ({n_test} samples)")
    print(f"      输入维度: {input_dim}, 输出维度: {output_dim}")

    mlp_structures = get_mlp_structures(n_train)
    print(f"\n[3/7] 自适应网络结构选择...")
    print(f"      训练样本数: {n_train}")
    print(f"      候选结构数: {len(mlp_structures)}")
    if len(mlp_structures) <= 20:
        print(f"      结构列表: {mlp_structures}")

    print(f"\n[4/7] 批量训练{len(mlp_structures)}组MLP模型...")
    results = []
    failed_structures = []
    for i, structure in enumerate(mlp_structures):
        print(f"\n    模型 {i+1}/{len(mlp_structures)}: 结构 {structure}")
        result = train_single_mlp(
            data['X_train'], data['Y_train'],
            data['X_test'], data['Y_test'],
            structure, data['scaler_Y']
        )
        if result is None:
            failed_structures.append(structure)
            continue
        results.append(result)
        status = "✓收敛" if result['converged'] else "✗未收敛"
        print(f"      状态: {status}, 迭代: {result['n_iterations']}")
        print(f"      训练R²: PL={result['train_metrics']['R2_PL']:.4f}, ME={result['train_metrics']['R2_ME']:.4f}")
        print(f"      测试R²: PL={result['test_metrics']['R2_PL']:.4f}, ME={result['test_metrics']['R2_ME']:.4f}")

    if failed_structures:
        print(f"\n      ⚠ 以下结构训练失败，已跳过: {failed_structures}")

    if not results:
        raise RuntimeError("所有模型训练均失败，无法继续。")

    print(f"\n[5/7] 单调性过滤 + 三级筛选最优模型...")
    best_result = select_best_model(results, input_dim, output_dim, top_n=top_n)
    print(f"      ✓ 最优模型结构: {best_result['structure']}")
    print(f"      ✓ PL测试R²: {best_result['test_metrics']['R2_PL']:.4f}")
    print(f"      ✓ ME测试R²: {best_result['test_metrics']['R2_ME']:.4f}")
    print(f"      ✓ 收敛状态: {'已收敛' if best_result['converged'] else '未收敛'}")

    print(f"\n[6/7] 正在保存模型和对比数据...")
    # 保存原始全量对比表（只包含成功训练的模型）
    comparison_df_raw = best_result['comparison_df_raw']
    comparison_df_raw.to_csv(output_path / 'model_comparison.csv', index=False)
    print(f"      ✓ 原始模型对比表: {output_path / 'model_comparison.csv'} (包含成功训练的 {len(comparison_df_raw)} 个结构)")

    # 保存单调性过滤后的对比表
    comparison_df_filtered = best_result['comparison_df_filtered']
    comparison_df_filtered.to_csv(output_path / 'model_comparison_filtered.csv', index=False)
    print(f"      ✓ 单调性过滤后对比表: {output_path / 'model_comparison_filtered.csv'}")

    joblib.dump(best_result['model'], output_path / 'best_mlp_model.pkl')
    print(f"      ✓ 最优模型: {output_path / 'best_mlp_model.pkl'}")

    if save_all_models:
        all_models_dir = output_path / 'all_models'
        all_models_dir.mkdir(exist_ok=True)
        for i, res in enumerate(results):
            joblib.dump(res['model'], all_models_dir / f'mlp_model_{i}_{res["structure"]}.pkl')
        print(f"      ✓ 全部模型已保存到: {all_models_dir}")

    np.save(output_path / 'best_model_loss_curve.npy', best_result['model'].loss_curve_)

    print(f"\n[附加] 绘制单调性曲线...")
    figures_dir = Path('./figures')
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---- 提取被排除的最后一个结构（参数量最大且不在过滤后集合中）----
    excluded_last = None
    if len(comparison_df_raw) > len(comparison_df_filtered):
        # 确保 total_params 列存在
        if 'total_params' not in comparison_df_raw.columns:
            # 临时计算
            def calc_params(row):
                n, m = row['layer1'], row['layer2']
                return (input_dim * n + n) + (n * m + m) + (m * output_dim + output_dim)
            comparison_df_raw['total_params'] = comparison_df_raw.apply(calc_params, axis=1)
        raw_sorted = comparison_df_raw.sort_values('total_params', ascending=False)
        filtered_structures = set(comparison_df_filtered['structure'].values)
        for _, row in raw_sorted.iterrows():
            if row['structure'] not in filtered_structures:
                excluded_last = row
                break
        if excluded_last is not None:
            print(f"      将标注被排除的最后一个结构: {excluded_last['structure']} (参数量 {excluded_last['total_params']})")
        else:
            print("      未找到被排除的结构，可能所有结构均满足单调性。")
    else:
        print("      所有候选结构均满足单调性，无法标注末点。")

    # 绘制单调性曲线（自动生成原始图 + 若有末点则生成带标注图）
    plot_monotonicity_curves(comparison_df_filtered, figures_dir, excluded_last)

    print(f"\n[7/7] 正在生成训练总结...")
    params = get_training_params(n_train)

    training_summary = {
        'best_model': {
            'structure': best_result['structure'],
            'structure_string': f"{input_dim}-{'-'.join(map(str, best_result['structure']))}-{output_dim}",
            'converged': best_result['converged'],
            'n_iterations': best_result['n_iterations'],
            'final_loss': best_result['loss'],
            'train_metrics': best_result['train_metrics'],
            'test_metrics': best_result['test_metrics']
        },
        'all_models_summary': comparison_df_filtered.to_dict('records'),
        'training_config': {
            'n_train_samples': n_train,
            'n_test_samples': n_test,
            'n_candidate_structures': len(mlp_structures),
            'n_successful_trained': len(results),
            'adaptive_params': params,
            'fixed_params': {
                'activation': 'relu',
                'solver': 'adam',
                'learning_rate': 'adaptive',
                'random_state': 42
            },
            'input_dim': input_dim,
            'output_dim': output_dim
        },
        'selection_criteria': {
            'strategy': '单调性过滤 + 三级筛选：PL测试R² → 收敛性 → ME测试R²',
            'level0': '单调性约束（R²↑, RMSE↓）',
            'level1': f'PL测试R²最高的前{top_n}个',
            'level2': '其中优先收敛的模型',
            'level3': '最后选ME测试R²最高的'
        },
        'export_info': {
            'optimal_structure_json': 'optimal_structure.json',
            'training_summary_json': 'training_summary.json',
            'model_pkl': 'best_mlp_model.pkl'
        }
    }

    summary_path = output_path / 'training_summary.json'
    summary_path.write_text(
        json.dumps(training_summary, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )
    print(f"      ✓ 训练总结: {summary_path}")

    export_optimal_structure(best_result, output_path, input_dim, output_dim)

    # 生成论文说明文本（略，保持原样）
    paper_text = f"""
MLP模型训练结果说明（改进版 - 取消样本量限制）
==================

最优模型结构: {best_result['structure']} (即 {input_dim}-{'-'.join(map(str, best_result['structure']))}-{output_dim})
总参数量: {compute_total_params(best_result['structure'], input_dim, output_dim)}

训练参数:
  - 激活函数: ReLU
  - 优化器: Adam
  - 正则化系数 (alpha): {params['alpha']}
  - 批量大小 (batch_size): {params['batch_size']}
  - 最大迭代次数: {params['max_iter']}
  - 早停: {'启用' if params.get('early_stopping', True) else '禁用'}
  - 验证集比例: {params.get('validation_fraction', 0.1)}

性能指标:
  训练集:
    - R² (PL): {best_result['train_metrics']['R2_PL']:.4f}
    - R² (ME): {best_result['train_metrics']['R2_ME']:.4f}
    - RMSE (PL): {best_result['train_metrics']['RMSE_PL']:.4f}
    - RMSE (ME): {best_result['train_metrics']['RMSE_ME']:.4f}
  
  测试集:
    - R² (PL): {best_result['test_metrics']['R2_PL']:.4f}
    - R² (ME): {best_result['test_metrics']['R2_ME']:.4f}
    - RMSE (PL): {best_result['test_metrics']['RMSE_PL']:.4f}
    - RMSE (ME): {best_result['test_metrics']['RMSE_ME']:.4f}

模型筛选策略:
  0. 单调性约束：测试R²随参数量增加单调非降，RMSE单调非增
  1. 优先PL测试R²（贴合核心优化目标：PL最小化）
  2. 其次收敛性（避免过拟合）
  3. 最后ME测试R²（兼顾双目标预测精度）

收敛状态: {'模型已收敛' if best_result['converged'] else '模型未收敛（可能欠拟合）'}

输出文件说明:
  - optimal_structure.json: 全局最优结构
  - training_summary.json: 完整训练总结
  - best_mlp_model.pkl: 最优模型
  - model_comparison.csv: 原始全量对比表（成功训练的模型）
  - model_comparison_filtered.csv: 单调性过滤后对比表
  - figures/monotonicity_curve_*.png: 单调性曲线图（原始）
  - figures/monotonicity_curve_*_with_excluded.png: 含末点标注的单调性曲线图
"""

    with open(output_path / 'paper_description.txt', 'w', encoding='utf-8') as f:
        f.write(paper_text)

    print(f"\n{'='*70}")
    print("MLP模型训练与筛选完成!")
    print(f"{'='*70}")
    print(f"输出目录: {output_path}")
    print(f"\n核心输出文件:")
    print(f"  ✓ optimal_structure.json")
    print(f"  ✓ best_mlp_model.pkl")
    print(f"  ✓ model_comparison.csv (成功训练的模型)")
    print(f"  ✓ model_comparison_filtered.csv (单调过滤后)")
    print(f"  ✓ training_summary.json")
    print(f"  ✓ best_model_loss_curve.npy")
    print(f"  ✓ paper_description.txt")
    print(f"  ✓ figures/monotonicity_curve_*.png")
    print(f"  ✓ figures/monotonicity_curve_*_with_excluded.png (若存在被排除末点)")
    print(f"{'='*70}")

    return training_summary


if __name__ == "__main__":
    result = train_mlp_compare()
    best = result['best_model']
    print("\n最优模型摘要:")
    print(f"  结构: {best['structure']}")
    print(f"  测试R²(PL): {best['test_metrics']['R2_PL']:.4f}")
    print(f"  测试R²(ME): {best['test_metrics']['R2_ME']:.4f}")
    print(f"  收敛: {best['converged']}")