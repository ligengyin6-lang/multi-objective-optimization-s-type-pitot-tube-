"""
data_utils.py - 全局数据处理工具库（最终优化版）

优化内容：
1. stratified_split 统一返回4个值，文档明确
2. 缓存目录可通过环境变量 DATA_UTILS_CACHE_DIR 配置，不可写时自动禁用
3. check_data_quality 无穷值过滤改为向量化操作
4. create_stratified_labels 增加最大重试次数防止死循环，改用字符串标签+编码避免冲突
5. normalize_data / standardize_data 增加常量列处理，保持输出类型与输入一致
6. remove_outliers 使用重置索引，避免位置/标签混淆
7. 添加 to_serializable 函数，统一处理 NumPy 类型序列化
8. 添加指数衰减模型及拟合函数（供其他脚本统一调用）
9. 提供全局样式设置函数 setup_academic_style
"""

import os
import sys
import warnings
import logging
import tempfile
from typing import Dict, List, Tuple, Union, Optional, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from joblib import Memory

# ---------------------- 日志配置 ----------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("data_utils")
warnings.filterwarnings("ignore")

# ---------------------- 可配置列名 ----------------------
DEFAULT_COLUMNS_ENV = os.environ.get("DATA_UTILS_COLUMNS", "")
if DEFAULT_COLUMNS_ENV:
    DEFAULT_COLUMNS = [c.strip() for c in DEFAULT_COLUMNS_ENV.split(",")]
else:
    DEFAULT_COLUMNS = ["pitch", "yaw", "T", "Re", "PL", "ME"]

# ---------------------- 缓存配置 ----------------------
CACHE_DIR = os.environ.get("DATA_UTILS_CACHE_DIR", "./.data_cache")
try:
    with tempfile.TemporaryFile(dir=CACHE_DIR) as tmpf:
        pass
    memory = Memory(CACHE_DIR, verbose=0)
    logger.info(f"缓存目录已启用: {CACHE_DIR}")
except Exception as e:
    memory = Memory(None, verbose=0)
    logger.warning(f"缓存目录不可用，已禁用缓存: {e}")

torch = None
tf = None


# ==============================
# 1. 随机种子固定
# ==============================
def set_global_seed(seed: int = 42) -> None:
    """固定全局随机种子，保障模型训练、优化、拟合、数据导出等所有涉及随机过程的环节可复现。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    import random
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        tf.keras.utils.set_random_seed(seed)
        tf.config.experimental.enable_op_determinism()
    except ImportError:
        pass

    logger.info(f"全局随机种子已固定：{seed}")


# ==============================
# 2. 数据加载
# ==============================
def load_raw_data(
        file_path: str,
        file_format: str = "auto",
        sep: str = None
) -> pd.DataFrame:
    """标准化读取原始数据，支持csv、txt等格式，严格遵循 DEFAULT_COLUMNS 列顺序。"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在：{file_path}")

    if file_format == "auto":
        file_format = file_path.split(".")[-1].lower()

    if file_format == "csv":
        sep = sep or ","
        df = pd.read_csv(file_path, sep=sep)
    elif file_format == "txt":
        sep = sep or r"\s+"
        df = pd.read_csv(file_path, sep=sep, header=None)
    else:
        raise ValueError(f"不支持的文件格式：{file_format}")

    if df.shape[1] != len(DEFAULT_COLUMNS):
        raise ValueError(f"数据列数错误！需要{len(DEFAULT_COLUMNS)}列，实际{df.shape[1]}列")

    if list(df.columns) != DEFAULT_COLUMNS:
        df.columns = DEFAULT_COLUMNS
        logger.warning("检测到无列名数据，已自动分配标准列名")
    else:
        df = df[DEFAULT_COLUMNS]

    logger.info(f"数据加载完成：{len(df)}行 × {df.shape[1]}列")
    return df


# ==============================
# 3. 数据质量校验
# ==============================
def check_data_quality(df: pd.DataFrame, target_columns: List[str] = None) -> Dict:
    """检测数据中的缺失值、无穷值、重复样本，输出详细质量报告。"""
    target_cols = target_columns or DEFAULT_COLUMNS
    data = df[target_cols].copy()
    report = {}

    missing = data.isnull().sum().to_dict()
    report["missing_values"] = missing

    inf_mask = np.isinf(data).sum().to_dict()
    report["infinite_values"] = inf_mask

    duplicates = data.duplicated().sum()
    report["duplicate_samples"] = duplicates

    clean_data = data.dropna()
    clean_data = clean_data[~np.isinf(clean_data).any(axis=1)]
    clean_data = clean_data.drop_duplicates()
    report["clean_samples"] = len(clean_data)
    report["total_samples"] = len(data)

    issues = []
    if sum(missing.values()) > 0:
        issues.append("存在缺失值")
    if sum(inf_mask.values()) > 0:
        issues.append("存在无穷值")
    if duplicates > 0:
        issues.append("存在重复样本")
    report["issues"] = issues if issues else ["数据质量良好"]
    return report


# ==============================
# 4. 异常检测
# ==============================
def detect_outliers_iqr(data: Union[np.ndarray, pd.DataFrame], k: float = 1.5) -> np.ndarray:
    """基于IQR四分位距检测异常样本。"""
    data = np.asarray(data)
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    q1 = np.percentile(data, 25, axis=0)
    q3 = np.percentile(data, 75, axis=0)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr

    outlier_mask = np.any((data < lower) | (data > upper), axis=1)
    outlier_idx = np.where(outlier_mask)[0]
    logger.info(f"IQR检测完成：发现{len(outlier_idx)}个异常值")
    return outlier_idx


def detect_outliers_3sigma(data: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
    """基于3σ准则检测异常样本。"""
    data = np.asarray(data)
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    lower = mean - 3 * std
    upper = mean + 3 * std

    outlier_mask = np.any((data < lower) | (data > upper), axis=1)
    outlier_idx = np.where(outlier_mask)[0]
    logger.info(f"3σ检测完成：发现{len(outlier_idx)}个异常值")
    return outlier_idx


# ==============================
# 5. 分层标签与采样
# ==============================
def create_stratified_labels(
        df: pd.DataFrame,
        yaw_col: str = "yaw",
        re_col: str = "Re",
        n_bins: int = None
) -> np.ndarray:
    """基于 yaw 和 Re 生成分层标签，使用字符串拼接 + LabelEncoder 避免数字组合冲突。"""
    data = df[[yaw_col, re_col]].copy()
    n_samples = len(data)

    if n_bins is None:
        if n_samples < 100:
            n_bins = 2
        elif n_samples < 300:
            n_bins = 3
        else:
            n_bins = 5

    original_n_bins = n_bins
    yaw_bins, re_bins = None, None
    max_attempts = 10
    attempts = 0

    while n_bins >= 2 and attempts < max_attempts:
        try:
            yaw_bins = pd.qcut(data[yaw_col], n_bins, labels=False, duplicates="drop")
            re_bins = pd.qcut(data[re_col], n_bins, labels=False, duplicates="drop")
            break
        except ValueError:
            n_bins -= 1
            attempts += 1
            logger.warning(f"分箱失败，自动降低为{n_bins}箱重试 (尝试次数{attempts}/{max_attempts})")
    else:
        logger.warning(f"等频分箱失败，改用等距分箱（{original_n_bins}箱）")
        yaw_bins = pd.cut(data[yaw_col], bins=original_n_bins, labels=False)
        re_bins = pd.cut(data[re_col], bins=original_n_bins, labels=False)
        n_bins = original_n_bins

    combo = yaw_bins.astype(str) + "_" + re_bins.astype(str)
    le = LabelEncoder()
    stratify_labels = le.fit_transform(combo)
    logger.info(f"分层标签生成完成：共{len(np.unique(stratify_labels))}个分层")
    return stratify_labels


def stratified_split(
        features: np.ndarray,
        targets: np.ndarray,
        stratify_labels: np.ndarray,
        test_size: float = None,
        random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按指定比例分层划分训练/测试集，确保工况分布一致。返回 (X_train, X_test, Y_train, Y_test)"""
    n_samples = len(features)
    if test_size is None:
        test_size = 0.2 if n_samples < 100 else 0.3

    unique_labels, counts = np.unique(stratify_labels, return_counts=True)
    min_count = counts.min()

    if min_count < 2:
        logger.warning("存在分层样本数<2，无法分层采样，自动切换为随机划分")
        x_train, x_test, y_train, y_test = train_test_split(
            features, targets, test_size=test_size, random_state=random_state
        )
    else:
        if min_count < 3 and test_size > 0.2:
            test_size = 0.2
            logger.warning(f"分层样本量过小，自动降低测试集比例为{test_size}")

        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(sss.split(features, stratify_labels))
        x_train, x_test = features[train_idx], features[test_idx]
        y_train, y_test = targets[train_idx], targets[test_idx]

    logger.info(f"分层划分完成：训练集{len(x_train)}，测试集{len(x_test)}")
    return x_train, x_test, y_train, y_test


# ==============================
# 6. 数据统计（带缓存）
# ==============================
@memory.cache
def get_data_statistics(df: pd.DataFrame, columns: List[str] = None) -> pd.DataFrame:
    """生成数据统计描述（均值、标准差、最值等），结果自动缓存。"""
    target_cols = columns or DEFAULT_COLUMNS
    data = df[target_cols].copy()

    stats_df = data.describe().T
    stats_df["median"] = data.median()
    stats_df["skewness"] = data.skew()
    stats_df["kurtosis"] = data.kurt()
    stats_df["missing_rate"] = data.isnull().mean() * 100

    logger.info("数据统计分析完成，结果已缓存")
    return stats_df.round(4)


# ==============================
# 7. 数据标准化/归一化（类型保持）
# ==============================
def normalize_data(data: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame]:
    """最小-最大归一化到[0,1]，常量列返回全0。保持输入输出类型一致。"""
    data_min = data.min()
    data_max = data.max()
    range_val = data_max - data_min
    if range_val < 1e-8:
        logger.warning("检测到常量列，归一化返回全0")
        if isinstance(data, pd.DataFrame):
            return pd.DataFrame(np.zeros_like(data), index=data.index, columns=data.columns)
        else:
            return np.zeros_like(data)
    normalized = (data - data_min) / (range_val + 1e-8)
    return normalized


def standardize_data(data: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame]:
    """Z-score标准化，标准差接近0时返回全0。保持输入输出类型一致。"""
    mean = data.mean()
    std = data.std()
    if std < 1e-8:
        logger.warning("检测到标准差接近0的列，标准化返回全0")
        if isinstance(data, pd.DataFrame):
            return pd.DataFrame(np.zeros_like(data), index=data.index, columns=data.columns)
        else:
            return np.zeros_like(data)
    standardized = (data - mean) / (std + 1e-8)
    return standardized


def remove_outliers(df: pd.DataFrame, outlier_positions: np.ndarray) -> pd.DataFrame:
    """根据位置索引删除DataFrame中的行（重置索引后操作，避免标签索引混淆）。"""
    if len(outlier_positions) == 0:
        return df.copy()
    df_reset = df.reset_index(drop=True)
    clean_df = df_reset.drop(index=outlier_positions).reset_index(drop=True)
    logger.info(f"剔除{len(outlier_positions)}个异常值，剩余{len(clean_df)}行")
    return clean_df


# ==============================
# 8. 通用序列化（NumPy → Python原生）
# ==============================
def to_serializable(obj: Any, depth: int = 0) -> Any:
    """递归转换 NumPy 类型、NaN、Inf 为 Python 原生类型或 None，便于 JSON 序列化。"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        if np.isnan(obj) or np.isinf(obj):
            if depth == 0:
                logger.warning(f"检测到 NaN/Inf，序列化为 None")
            return None
        return float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: to_serializable(v, depth+1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v, depth+1) for v in obj]
    return obj


# ==============================
# 9. 指数衰减模型与拟合（供其他脚本统一调用）
# ==============================
def exp_decay_model(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """指数衰减模型: y = a * exp(-b * x) + c"""
    return a * np.exp(-b * x) + c


def fit_exponential_decay(
    x: np.ndarray,
    y: np.ndarray,
    r2_threshold: float = 0.6,
    bounds_a: Tuple[float, float] = (0, np.inf),
    bounds_b: Tuple[float, float] = (0, np.inf),
    bounds_c: Tuple[float, float] = (-np.inf, np.inf),
    maxfev: int = 20000
) -> Dict[str, Any]:
    """
    拟合指数衰减模型 y = a * exp(-b * x) + c。
    返回包含 success, params, r2, qualified 等信息的字典。
    """
    result = {
        'success': False,
        'model': 'y = a * exp(-b * x) + c',
        'params': {'a': 0.0, 'b': 0.0, 'c': 0.0},
        'r2': 0.0,
        'qualified': False,
        'error': None
    }
    if len(x) < 5:
        result['error'] = '样本数不足(需要≥5)'
        return result

    try:
        a_init = max(y.max() - y.min(), 1e-6)
        b_init = 0.01
        c_init = y.min()

        popt = curve_fit(
            exp_decay_model, x, y,
            p0=[a_init, b_init, c_init],
            bounds=([bounds_a[0], bounds_b[0], bounds_c[0]],
                    [bounds_a[1], bounds_b[1], bounds_c[1]]),
            maxfev=maxfev
        )[0]

        a_fit, b_fit, c_fit = popt
        y_fit = exp_decay_model(x, a_fit, b_fit, c_fit)

        ss_res = np.sum((y - y_fit) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        result['success'] = True
        result['params'] = {'a': float(a_fit), 'b': float(b_fit), 'c': float(c_fit)}
        result['r2'] = float(r2)
        result['qualified'] = r2 >= r2_threshold
    except Exception as e:
        result['error'] = str(e)

    return result


# ==============================
# 10. 学术绘图样式设置
# ==============================
def setup_academic_style() -> None:
    """设置论文常用 matplotlib 样式。"""
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 13
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['axes.linewidth'] = 1.0
    plt.rcParams['axes.edgecolor'] = 'black'
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['savefig.facecolor'] = 'white'
    plt.rcParams['figure.dpi'] = 300


# ---------------------- 模块自检 ----------------------
if __name__ == "__main__":
    set_global_seed(42)
    test_data = pd.DataFrame(np.random.randn(100, 6), columns=DEFAULT_COLUMNS)

    quality_report = check_data_quality(test_data)
    print("数据质量报告：", quality_report)

    outliers = detect_outliers_iqr(test_data)
    print(f"异常值数量：{len(outliers)}")

    stats_result = get_data_statistics(test_data)
    print("\n数据统计：\n", stats_result.head())

    stratify_labels = create_stratified_labels(test_data)
    features = test_data.drop(columns=["PL", "ME"]).values
    targets = test_data[["PL", "ME"]].values
    x_train, x_test, y_train, y_test = stratified_split(features, targets, stratify_labels)

    print(f"\n训练集大小：{len(x_train)}，测试集大小：{len(x_test)}")
    assert len(x_train) + len(x_test) == len(features)
    assert len(y_train) + len(y_test) == len(targets)

    sample = {"a": np.float64(1.2), "b": np.array([1,2,3]), "c": np.nan}
    serialized = to_serializable(sample)
    print("\n序列化测试:", serialized)

    x_test_fit = np.linspace(0, 10, 20)
    y_test_fit = 5 * np.exp(-0.5 * x_test_fit) + 1 + np.random.normal(0, 0.1, 20)
    fit_res = fit_exponential_decay(x_test_fit, y_test_fit)
    print("\n指数拟合测试:", fit_res['success'], f"R²={fit_res['r2']:.3f}")

    logger.info("✅ 数据工具库自检完成，所有功能正常运行")