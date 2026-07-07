# first line: 287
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
