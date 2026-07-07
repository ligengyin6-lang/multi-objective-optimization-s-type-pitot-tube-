"""
preprocess_data.py - 数据净化与标准化（最终优化版）

改进内容：
- 复用 data_utils 中的绘图样式、指数拟合函数，避免重复代码
- 增强参数验证和文件存在性检查
- 标准化后极端值检查结果写入报告
- 完善错误处理和日志输出
"""

import argparse
import json
import joblib
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit

from data_utils import (
    set_global_seed,
    detect_outliers_iqr,
    detect_outliers_3sigma,
    to_serializable,
    setup_academic_style,
    exp_decay_model,
    fit_exponential_decay,
)


# ==============================
# 命令行参数
# ==============================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="数据预处理脚本")
    parser.add_argument("--input_dir", type=str, default="./prepared_data",
                        help="输入数据目录（由 prepare_data.py 生成）")
    parser.add_argument("--output_dir", type=str, default="./preprocessed_data",
                        help="输出目录")
    parser.add_argument("--test_size", type=float, default=0.3,
                        help="测试集比例 (0,1)")
    parser.add_argument("--r2_threshold", type=float, default=0.6,
                        help="指数拟合R²阈值")
    parser.add_argument("--residual_sigma", type=float, default=3.0,
                        help="残差过滤σ倍数")
    parser.add_argument("--keep_on_fail", action="store_true",
                        help="指数拟合失败时保留所有数据（跳过过滤），否则报错")
    parser.add_argument("--std_threshold", type=float, default=5.0,
                        help="标准化后极端值检查阈值（默认5σ）")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """验证命令行参数的合法性。"""
    if not (0 < args.test_size < 1):
        raise ValueError(f"test_size 必须在 (0,1) 范围内，当前为 {args.test_size}")
    if args.residual_sigma <= 0:
        raise ValueError(f"residual_sigma 必须为正数，当前为 {args.residual_sigma}")
    if args.std_threshold <= 0:
        raise ValueError(f"std_threshold 必须为正数，当前为 {args.std_threshold}")


# ==============================
# 指数特征分析（使用统一的拟合函数）
# ==============================
def analyze_exponential_feature(
    y_data: np.ndarray,
    output_dir: Path,
    r2_threshold: float = 0.6,
    residual_sigma: float = 3.0,
    keep_on_fail: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """基于指数衰减模型过滤异常点（PL-ME关系）。返回有效索引和分析报告。"""
    setup_academic_style()
    pl = y_data[:, 0]
    me = y_data[:, 1]

    print("\n    [指数特征分析] PL-ME 单一指数衰减模型全局拟合")
    fit_result = fit_exponential_decay(pl, me, r2_threshold)

    if not fit_result['success'] or not fit_result.get('qualified', False):
        if keep_on_fail:
            print(f"    ⚠ 指数拟合不合格/失败，根据 --keep_on_fail 保留所有数据（跳过过滤）")
            valid_indices = np.arange(len(y_data))
            analysis_report = {
                "exponential_fit": {
                    "success": fit_result['success'],
                    "qualified": fit_result.get('qualified', False),
                    "r2": fit_result.get('r2', 0.0),
                    "error": fit_result.get('error', 'R²过低或拟合失败')
                },
                "filtering": {
                    "filtered": False,
                    "note": "拟合不合格，未过滤数据",
                    "valid_samples": len(valid_indices),
                    "removed_samples": 0,
                    "removed_ratio": 0.0
                }
            }
            return valid_indices, analysis_report
        else:
            error_msg = (
                f"指数拟合失败 (R²={fit_result.get('r2', 0):.3f} < {r2_threshold}) "
                f"且未设置 --keep_on_fail。请检查数据或使用 --keep_on_fail 跳过过滤。"
            )
            raise RuntimeError(error_msg)

    # 计算残差并过滤
    p = fit_result['params']
    me_pred = exp_decay_model(pl, p['a'], p['b'], p['c'])
    residuals = np.abs(me - me_pred)
    mu_res = np.mean(residuals)
    std_res = np.std(residuals)
    residual_threshold = mu_res + residual_sigma * std_res

    valid_mask = residuals <= residual_threshold
    valid_indices = np.where(valid_mask)[0]

    print(f"    残差均值: {mu_res:.4f}, 标准差: {std_res:.4f}")
    print(f"    残差阈值 = {residual_threshold:.4f} (基于 {residual_sigma}σ 原则)")
    print(f"    保留样本：{len(valid_indices)} / {len(pl)} ({len(valid_indices)/len(pl)*100:.1f}%)")

    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax1, ax2 = axes[0], axes[1]

    ax1.scatter(pl, me, c='lightgray', s=30, alpha=0.6, label='Original data')
    if fit_result['success']:
        pl_sorted = np.linspace(pl.min(), pl.max(), 300)
        me_curve = exp_decay_model(pl_sorted, p['a'], p['b'], p['c'])
        ax1.plot(pl_sorted, me_curve, 'b-', linewidth=2.5,
                 label=f'Exp decay fit: $R^2$={fit_result["r2"]:.3f}')
    ax1.set_xlabel('PL (Pressure Loss)')
    ax1.set_ylabel('ME (Measurement Error)')
    ax1.set_title('PL-ME Scatter with Exponential Decay Fit')
    ax1.legend(loc='best', frameon=False)
    ax1.grid(True, alpha=0.3, linestyle='--')

    ax2.scatter(pl[valid_mask], me[valid_mask], c='steelblue', s=30,
                alpha=0.7, label=f'Valid (n={len(valid_indices)})')
    ax2.scatter(pl[~valid_mask], me[~valid_mask], c='crimson', s=30,
                marker='x', label=f'Removed (n={len(pl)-len(valid_indices)})')
    if fit_result['success']:
        ax2.plot(pl_sorted, me_curve, 'b--', linewidth=1.5, alpha=0.7, label='Fit curve')
    ax2.set_xlabel('PL (Pressure Loss)')
    ax2.set_ylabel('ME (Measurement Error)')
    ax2.set_title('Filtered Data (Exponential Decay Check)')
    ax2.legend(loc='best', frameon=False)
    ax2.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    save_path = figures_dir / "pl_me_exponential_check.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    图表已保存: {save_path}")

    analysis_report = {
        "exponential_fit": {
            "success": fit_result['success'],
            "qualified": fit_result.get('qualified', False),
            "params": fit_result.get('params', {}),
            "r2": fit_result.get('r2', 0.0),
            "error": fit_result.get('error', None)
        },
        "filtering": {
            "method": f"{residual_sigma}σ (mean + {residual_sigma}*std)",
            "residual_mean": float(mu_res),
            "residual_std": float(std_res),
            "threshold": float(residual_threshold),
            "valid_samples": len(valid_indices),
            "removed_samples": len(pl) - len(valid_indices),
            "removed_ratio": float((len(pl) - len(valid_indices)) / len(pl))
        }
    }

    return valid_indices, analysis_report


# ==============================
# 异常值剔除辅助函数
# ==============================
def filter_outlier_rows(
    x_data: np.ndarray,
    y_data: np.ndarray,
    outlier_indices_x: np.ndarray,
    outlier_indices_y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """合并输入和输出中的异常索引，返回过滤后的数据及有效索引。"""
    all_outliers = np.unique(np.concatenate([outlier_indices_x, outlier_indices_y]))
    mask = np.ones(len(x_data), dtype=bool)
    mask[all_outliers] = False
    return x_data[mask], y_data[mask], np.where(mask)[0]


def check_standardized_data(data: np.ndarray, name: str, threshold: float = 5.0) -> Dict:
    """检查标准化后的数据是否存在极端值，返回超出数量和比例。"""
    out = np.sum(np.abs(data) > threshold)
    ratio = out / len(data) * 100 if len(data) > 0 else 0
    if out > 0:
        print(f"    ⚠ {name} 存在 |x|>{threshold} 的极端值：{out} 个 ({ratio:.2f}%)")
    return {"name": name, "count": int(out), "ratio": ratio}


def save_preprocessing_report(output_path: Path, report_data: Dict[str, Any]) -> None:
    """保存预处理报告为 JSON，使用 to_serializable 确保格式兼容。"""
    report_path = output_path / "preprocessing_report.json"
    report_path.write_text(
        json.dumps(to_serializable(report_data), ensure_ascii=False, indent=2),
        encoding='utf-8'
    )
    print(f"    预处理报告已保存: {report_path}")


# ==============================
# 主预处理流程
# ==============================
def preprocess_data(cli_args: argparse.Namespace) -> Dict[str, Any]:
    print("=" * 60)
    print("数据净化与标准化（最终优化版）")
    print("=" * 60)

    validate_args(cli_args)

    set_global_seed(42)
    print("[1/7] 随机种子已固定为42")

    output_path = Path(cli_args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"[2/7] 输出目录: {output_path}")

    input_path = Path(cli_args.input_dir)
    required_files = ["X_prepared.npy", "Y_prepared.npy", "stratified_labels.npy"]
    for fname in required_files:
        file_path = input_path / fname
        if not file_path.exists():
            raise FileNotFoundError(f"缺少必需文件: {file_path}。请先运行 prepare_data.py 生成数据。")

    print(f"[3/7] 正在加载数据: {cli_args.input_dir}")
    x_data = np.load(input_path / "X_prepared.npy")
    y_data = np.load(input_path / "Y_prepared.npy")
    stratified_labels = np.load(input_path / "stratified_labels.npy")
    print(f"      原始数据: X{x_data.shape}, Y{y_data.shape}")

    original_samples = len(x_data)

    print("\n[4/7] 指数特征检测与过滤...")
    valid_idx, exp_report = analyze_exponential_feature(
        y_data, output_path,
        r2_threshold=cli_args.r2_threshold,
        residual_sigma=cli_args.residual_sigma,
        keep_on_fail=cli_args.keep_on_fail
    )
    x_filtered = x_data[valid_idx]
    y_filtered = y_data[valid_idx]
    stratified_labels_filtered = stratified_labels[valid_idx]
    exp_removed = original_samples - len(x_filtered)
    print(f"      指数过滤后: {len(x_filtered)} / {original_samples} (剔除 {exp_removed} 个)")

    if len(x_filtered) < 5:
        raise RuntimeError(f"指数过滤后样本量不足 5 个（当前 {len(x_filtered)}），无法继续。请检查数据或调整参数。")

    print("\n[5/7] 双重异常过滤...")
    outlier_indices_x = detect_outliers_3sigma(x_filtered)
    outlier_indices_y = detect_outliers_iqr(y_filtered)
    print(f"      输入特征异常(3σ): {len(outlier_indices_x)} 个")
    print(f"      目标变量异常(IQR): {len(outlier_indices_y)} 个")

    x_clean, y_clean, clean_idx = filter_outlier_rows(
        x_filtered, y_filtered, outlier_indices_x, outlier_indices_y
    )
    stratified_labels_clean = stratified_labels_filtered[clean_idx]
    outlier_removed = len(x_filtered) - len(x_clean)
    print(f"      异常剔除后: {len(x_clean)} / {len(x_filtered)} (剔除 {outlier_removed} 个)")
    print(f"      总保留样本: {len(x_clean)} / {original_samples} ({len(x_clean)/original_samples*100:.1f}%)")

    print("\n[6/7] 分层划分训练/测试集...")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=cli_args.test_size, random_state=42)
    train_idx, test_idx = next(sss.split(x_clean, stratified_labels_clean))

    x_train = x_clean[train_idx]
    x_test = x_clean[test_idx]
    y_train = y_clean[train_idx]
    y_test = y_clean[test_idx]
    train_labels = stratified_labels_clean[train_idx]
    test_labels = stratified_labels_clean[test_idx]

    print(f"      训练集: {len(x_train)} 样本 ({len(x_train)/len(x_clean)*100:.1f}%)")
    print(f"      测试集: {len(x_test)} 样本 ({len(x_test)/len(x_clean)*100:.1f}%)")

    print("\n[7/7] 独立标准化...")
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train_scaled = scaler_x.fit_transform(x_train)
    x_test_scaled = scaler_x.transform(x_test)
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)
    print(f"      输入标准化完成: 均值={scaler_x.mean_.round(4)}, 标准差={np.sqrt(scaler_x.var_).round(4)}")
    print(f"      输出标准化完成: 均值={scaler_y.mean_.round(4)}, 标准差={np.sqrt(scaler_y.var_).round(4)}")

    print("\n      标准化后极端值检查:")
    extreme_reports = []
    for name, data in [("X_train", x_train_scaled), ("X_test", x_test_scaled),
                       ("Y_train", y_train_scaled), ("Y_test", y_test_scaled)]:
        rep = check_standardized_data(data, name, threshold=cli_args.std_threshold)
        extreme_reports.append(rep)

    print("\n      保存数据文件...")
    np.save(output_path / "X_train_scaled.npy", x_train_scaled)
    np.save(output_path / "X_test_scaled.npy", x_test_scaled)
    np.save(output_path / "Y_train_scaled.npy", y_train_scaled)
    np.save(output_path / "Y_test_scaled.npy", y_test_scaled)

    np.save(output_path / "X_train.npy", x_train)
    np.save(output_path / "X_test.npy", x_test)
    np.save(output_path / "Y_train.npy", y_train)
    np.save(output_path / "Y_test.npy", y_test)

    np.save(output_path / "X_clean.npy", x_clean)
    np.save(output_path / "Y_clean.npy", y_clean)
    np.save(output_path / "stratified_labels_clean.npy", stratified_labels_clean)

    np.save(output_path / "train_labels.npy", train_labels)
    np.save(output_path / "test_labels.npy", test_labels)
    np.save(output_path / "train_indices.npy", train_idx)
    np.save(output_path / "test_indices.npy", test_idx)

    joblib.dump(scaler_x, output_path / "scaler_X.pkl")
    joblib.dump(scaler_y, output_path / "scaler_Y.pkl")

    train_df = pd.DataFrame(
        np.column_stack([x_train, y_train]),
        columns=['pitch', 'yaw', 'T', 'Re', 'PL', 'ME']
    )
    test_df = pd.DataFrame(
        np.column_stack([x_test, y_test]),
        columns=['pitch', 'yaw', 'T', 'Re', 'PL', 'ME']
    )
    train_df.to_csv(output_path / 'train_data_original.csv', index=False)
    test_df.to_csv(output_path / 'test_data_original.csv', index=False)

    report = {
        "preprocessing_date": str(np.datetime64('now')),
        "input_directory": str(cli_args.input_dir),
        "output_directory": str(cli_args.output_dir),
        "random_seed": 42,
        "test_size": cli_args.test_size,
        "std_threshold": cli_args.std_threshold,
        "sample_counts": {
            "original_samples": original_samples,
            "after_exp_filter": len(x_filtered),
            "exp_removed": exp_removed,
            "after_outlier_filter": len(x_clean),
            "outlier_removed": outlier_removed,
            "total_removed": original_samples - len(x_clean),
            "final_samples": len(x_clean),
            "train_samples": len(x_train),
            "test_samples": len(x_test)
        },
        "exponential_analysis": exp_report,
        "outlier_statistics": {
            "input_3sigma_count": len(outlier_indices_x),
            "target_iqr_count": len(outlier_indices_y)
        },
        "standardization": {
            "X_mean": scaler_x.mean_.tolist(),
            "X_std": np.sqrt(scaler_x.var_).tolist(),
            "Y_mean": scaler_y.mean_.tolist(),
            "Y_std": np.sqrt(scaler_y.var_).tolist()
        },
        "extreme_value_check": extreme_reports,
        "parameters_used": {
            "r2_threshold": cli_args.r2_threshold,
            "residual_sigma": cli_args.residual_sigma,
            "keep_on_fail": cli_args.keep_on_fail
        }
    }
    save_preprocessing_report(output_path, report)

    print("\n" + "=" * 60)
    print("✅ 数据净化与标准化完成!")
    print(f"   输出目录: {output_path}")
    print("=" * 60)

    return {"train_samples": len(x_train), "test_samples": len(x_test)}


if __name__ == "__main__":
    args = parse_args()
    try:
        result = preprocess_data(args)
        print(f"\n最终结果: 训练集 {result['train_samples']} 样本, 测试集 {result['test_samples']} 样本")
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\n错误: {e}")
        exit(1)
    except Exception as e:
        print(f"\n未预期的错误: {e}")
        exit(1)