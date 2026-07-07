"""
prepare_data.py - 数据预处理入口（优化版）
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict

import numpy as np
import pandas as pd

from data_utils import (
    set_global_seed,
    load_raw_data,
    check_data_quality,
    create_stratified_labels,
    get_data_statistics,
    DEFAULT_COLUMNS,
    to_serializable,          # 统一从 data_utils 导入
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="数据预处理（原始数据加载、清洗、分层标签生成）")
    parser.add_argument("input_file", nargs="?", default=None,
                        help="原始数据文件路径（若不指定则自动查找 data.txt/data.csv）")
    parser.add_argument("--output_dir", type=str, default="./prepared_data",
                        help="输出目录（默认 ./prepared_data）")
    parser.add_argument("--min_samples", type=int, default=50,
                        help="最小样本量要求（默认 50）")
    parser.add_argument("--overwrite", action="store_true",
                        help="是否强制覆盖已有输出目录（若目录存在则删除重建）")
    parser.add_argument("--timestamp", action="store_true",
                        help="是否在输出目录名后添加时间戳（用于版本管理，与 --overwrite 互斥）")
    parser.add_argument("--max_missing_ratio", type=float, default=0.1,
                        help="缺失率允许最大值（超过则中断，默认 0.1）")
    parser.add_argument("--max_infinite_ratio", type=float, default=0.1,
                        help="无穷值比例允许最大值（超过则中断，默认 0.1）")
    return parser.parse_args()


def validate_data_format(df: pd.DataFrame, min_samples: int = 50) -> Dict:
    """校验数据格式：样本量、列数、必需列名。"""
    result = {
        'valid': True,
        'message': [],
        'n_samples': len(df),
        'n_features': len(DEFAULT_COLUMNS) - 2,
        'n_targets': 2
    }
    if len(df) < min_samples:
        result['valid'] = False
        result['message'].append(f"样本量不足: {len(df)} < {min_samples}")

    if len(df.columns) < len(DEFAULT_COLUMNS):
        result['valid'] = False
        result['message'].append(f"列数不足: {len(df.columns)} < {len(DEFAULT_COLUMNS)}")
    else:
        result['n_features'] = len(DEFAULT_COLUMNS) - 2
        result['n_targets'] = 2

    missing_cols = set(DEFAULT_COLUMNS) - set(df.columns)
    if missing_cols:
        result['valid'] = False
        result['message'].append(f"缺少必需列: {missing_cols}")

    if result['valid']:
        result['message'].append("数据格式校验通过")
    return result


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """清洗数据：删除缺失值、无穷值、重复行。"""
    initial_count = len(df)
    df_clean = df.dropna()
    after_missing = len(df_clean)

    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        mask = ~np.isinf(df_clean[numeric_cols]).any(axis=1)
        df_clean = df_clean[mask]
    after_infinite = len(df_clean)

    df_clean = df_clean.drop_duplicates()
    after_duplicate = len(df_clean)

    print(f"数据清洗报告:")
    print(f"  原始样本数: {initial_count}")
    print(f"  删除缺失值后: {after_missing} (删除 {initial_count - after_missing} 个)")
    print(f"  删除无穷值后: {after_infinite} (删除 {after_missing - after_infinite} 个)")
    print(f"  删除重复值后: {after_duplicate} (删除 {after_infinite - after_duplicate} 个)")
    print(f"  最终有效样本数: {after_duplicate}")
    return df_clean


def safe_save_npy(filepath: Path, data: np.ndarray, max_retries: int = 3) -> None:
    """安全保存 .npy 文件，处理权限冲突。"""
    for attempt in range(max_retries):
        try:
            np.save(filepath, data)
            return
        except PermissionError:
            if attempt == max_retries - 1:
                raise
            print(f"      权限错误，尝试删除已存在文件: {filepath}")
            if filepath.exists():
                filepath.unlink()
        except OSError:
            if attempt == max_retries - 1:
                raise


def safe_save_csv(filepath: Path, df: pd.DataFrame, max_retries: int = 3) -> None:
    """安全保存 CSV 文件，处理权限冲突。"""
    for attempt in range(max_retries):
        try:
            df.to_csv(filepath, index=False)
            return
        except PermissionError:
            if attempt == max_retries - 1:
                raise
            print(f"      权限错误，尝试删除已存在文件: {filepath}")
            if filepath.exists():
                filepath.unlink()
        except OSError:
            if attempt == max_retries - 1:
                raise


def find_default_input_file() -> str:
    """查找当前目录下的默认数据文件（data.txt 或 data.csv）。"""
    if os.path.exists('data.txt'):
        return 'data.txt'
    if os.path.exists('data.csv'):
        return 'data.csv'
    return None


def prepare_data(
    input_file: str,
    output_dir: str = "./prepared_data",
    min_samples: int = 50,
    overwrite: bool = False,
    use_timestamp: bool = False,
    max_missing_ratio: float = 0.1,
    max_infinite_ratio: float = 0.1
) -> Dict:
    """数据预处理主流程。"""
    print("=" * 60)
    print("数据预处理入口: prepare_data.py (优化版)")
    print("=" * 60)

    set_global_seed(42)
    print("[1/6] 随机种子已固定为42")

    output_path = Path(output_dir)
    if use_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(f"{output_dir}_{timestamp}")

    if output_path.exists():
        if overwrite:
            print(f"[2/6] 输出目录已存在，将强制覆盖: {output_path}")
            shutil.rmtree(output_path)
            output_path.mkdir(parents=True)
        else:
            print(f"[2/6] 输出目录已存在: {output_path}")
            raise FileExistsError(
                f"输出目录 {output_path} 已存在，请使用 --overwrite 强制覆盖，"
                f"或使用 --timestamp 创建带时间戳的新目录。"
            )
    else:
        print(f"[2/6] 创建输出目录: {output_path}")
        output_path.mkdir(parents=True)

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"输入文件不存在: {input_file}")

    print(f"[3/6] 正在加载原始数据: {input_file}")
    df = load_raw_data(input_file)
    print(f"      成功加载 {len(df)} 条样本，{len(df.columns)} 列数据")

    if list(df.columns) != DEFAULT_COLUMNS:
        df = df[DEFAULT_COLUMNS]
        print("      已按标准顺序重排列")

    print("[4/6] 正在校验数据格式...")
    validation = validate_data_format(df, min_samples)
    if not validation['valid']:
        raise ValueError(f"数据格式校验失败: {'; '.join(validation['message'])}")
    print(f"      {validation['message'][0]}")
    print(f"      特征维度: {validation['n_features']}, 目标维度: {validation['n_targets']}")

    print("[5/6] 正在执行数据质量排查...")
    quality_report = check_data_quality(df)
    total = quality_report['total_samples']
    missing_ratio = sum(quality_report['missing_values'].values()) / total if total > 0 else 0
    infinite_ratio = sum(quality_report['infinite_values'].values()) / total if total > 0 else 0

    print(f"      总样本数: {total}")
    if quality_report['missing_values']:
        print(f"      缺失值: {quality_report['missing_values']} (缺失率: {missing_ratio:.2%})")
    if quality_report['infinite_values']:
        print(f"      无穷值: {quality_report['infinite_values']} (无穷率: {infinite_ratio:.2%})")
    if quality_report['duplicate_samples'] > 0:
        print(f"      重复样本: {quality_report['duplicate_samples']}个")

    if missing_ratio > max_missing_ratio:
        raise ValueError(f"缺失率 {missing_ratio:.2%} 超过阈值 {max_missing_ratio:.2%}，请检查原始数据")
    if infinite_ratio > max_infinite_ratio:
        raise ValueError(f"无穷率 {infinite_ratio:.2%} 超过阈值 {max_infinite_ratio:.2%}，请检查原始数据")

    df_clean = clean_data(df)
    if len(df_clean) < min_samples:
        raise ValueError(f"清洗后样本量 {len(df_clean)} 仍小于最小要求 {min_samples}，无法继续")

    feature_cols = DEFAULT_COLUMNS[:4]
    target_cols = DEFAULT_COLUMNS[4:6]

    X = df_clean[feature_cols].values
    Y = df_clean[target_cols].values
    print(f"      输入特征X形状: {X.shape}")
    print(f"      目标变量Y形状: {Y.shape}")

    print("      正在生成分层标签...")
    stratified_labels = create_stratified_labels(df_clean)
    unique_labels, counts = np.unique(stratified_labels, return_counts=True)
    print(f"      分层标签类别数: {len(unique_labels)}")

    small_strata = [f"层{label}({cnt})" for label, cnt in zip(unique_labels, counts) if cnt < 3]
    if small_strata:
        print(f"      ⚠ 警告：以下分层样本数 < 3，可能影响后续分层划分: {', '.join(small_strata)}")
        print(f"      建议检查 yaw/Re 分布或减少分箱数量")

    print("[6/6] 正在生成统计报告...")
    stats = get_data_statistics(df_clean)

    print("      正在保存处理后的数据...")
    try:
        safe_save_npy(output_path / 'X_prepared.npy', X)
        safe_save_npy(output_path / 'Y_prepared.npy', Y)
        safe_save_npy(output_path / 'stratified_labels.npy', stratified_labels)
        safe_save_csv(output_path / 'data_prepared.csv', df_clean)
        safe_save_csv(output_path / 'statistics_report.csv', stats)
    except PermissionError as e:
        print(f"\n      致命错误：无法保存文件 - {e}")
        print("      请关闭可能占用输出文件的程序（如 Excel）后重新运行")
        print(f"      或手动删除目录: {output_path}")
        raise

    summary = {
        'input_file': input_file,
        'total_samples': len(df),
        'clean_samples': len(df_clean),
        'removed_samples': len(df) - len(df_clean),
        'n_features': X.shape[1],
        'n_targets': Y.shape[1],
        'feature_columns': feature_cols,
        'target_columns': target_cols,
        'stratified_bins': len(unique_labels),
        'output_dir': str(output_path),
        'small_strata_warning': len(small_strata) > 0,
        'missing_ratio': missing_ratio,
        'infinite_ratio': infinite_ratio
    }
    json_path = output_path / 'preparation_summary.json'
    json_path.write_text(
        json.dumps(to_serializable(summary), ensure_ascii=False, indent=2),
        encoding='utf-8'
    )

    print("=" * 60)
    print("数据预处理完成!")
    print(f"输出目录: {output_path}")
    print(f"保存文件:")
    print(f"  - X_prepared.npy (输入特征)")
    print(f"  - Y_prepared.npy (目标变量)")
    print(f"  - stratified_labels.npy (分层标签)")
    print(f"  - data_prepared.csv (完整数据CSV)")
    print(f"  - statistics_report.csv (统计报告)")
    print(f"  - preparation_summary.json (处理摘要)")
    print("=" * 60)

    return summary


if __name__ == "__main__":
    args = parse_args()

    if args.input_file is None:
        default_file = find_default_input_file()
        if default_file is None:
            print("错误: 未找到默认数据文件(data.txt或data.csv)")
            print("用法: python prepare_data.py <数据文件路径> [选项]")
            sys.exit(1)
        input_file = default_file
        print(f"未指定输入文件，自动使用: {input_file}")
    else:
        input_file = args.input_file

    try:
        result = prepare_data(
            input_file=input_file,
            output_dir=args.output_dir,
            min_samples=args.min_samples,
            overwrite=args.overwrite,
            use_timestamp=args.timestamp,
            max_missing_ratio=args.max_missing_ratio,
            max_infinite_ratio=args.max_infinite_ratio
        )
        print("\n预处理摘要:")
        print(f"  原始样本数: {result['total_samples']}")
        print(f"  清洗后样本数: {result['clean_samples']}")
        print(f"  删除样本数: {result['removed_samples']}")
        print(f"  输出目录: {result['output_dir']}")
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        print(f"\n错误: {e}")
        sys.exit(1)
    except PermissionError as e:
        print(f"\n权限错误: {e}")
        print("请确保没有其他程序占用输出文件（如 Excel 打开 CSV），然后重试。")
        sys.exit(1)