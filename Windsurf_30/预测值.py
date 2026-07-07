"""
export_predictions_to_excel.py - 导出 MLP 模型全部预测值到 Excel

功能：
1. 加载预处理数据（X_train_scaled, X_test_scaled, Y_train_orig, Y_test_orig, scaler_X, scaler_Y）
2. 加载最优 MLP 模型（best_mlp_model.pkl）
3. 预测训练集和测试集（输出反归一化到原始尺度）
4. 计算每个样本的绝对误差、相对误差（PL 和 ME）
5. 将训练集和测试集合并为一个 Excel 文件，包含以下字段：
   - Dataset (train/test)
   - Original_Index (在原始数组中的位置)
   - True_PL, Pred_PL, AbsError_PL, RelError_PL (%)
   - True_ME, Pred_ME, AbsError_ME, RelError_ME (%)
6. 可选：额外生成一个汇总 sheet 记录整体指标
"""

import numpy as np
import pandas as pd
from pathlib import Path
import joblib

# ================== 配置路径 ==================
DATA_DIR = './preprocessed_data'  # 预处理数据目录
MODEL_DIR = './model_training'  # 训练输出目录（包含最优模型）
OUTPUT_EXCEL = './validation_results/all_predictions.xlsx'  # 输出 Excel 路径

# ================== 加载数据 ==================
print("=" * 60)
print("导出 MLP 全部预测值到 Excel")
print("=" * 60)

print("[1/5] 加载预处理数据...")
X_train_scaled = np.load(Path(DATA_DIR) / 'X_train_scaled.npy')
X_test_scaled = np.load(Path(DATA_DIR) / 'X_test_scaled.npy')
Y_train_orig = np.load(Path(DATA_DIR) / 'Y_train.npy')  # 原始尺度真实值
Y_test_orig = np.load(Path(DATA_DIR) / 'Y_test.npy')
scaler_Y = joblib.load(Path(DATA_DIR) / 'scaler_Y.pkl')

# 可选：加载 X 标准化器（本脚本不直接使用，但可供后续扩展）
scaler_X = joblib.load(Path(DATA_DIR) / 'scaler_X.pkl')

print(f"  训练集: {X_train_scaled.shape[0]} 样本, 测试集: {X_test_scaled.shape[0]} 样本")

print("[2/5] 加载最优 MLP 模型...")
model_path = Path(MODEL_DIR) / 'best_mlp_model.pkl'
if not model_path.exists():
    raise FileNotFoundError(f"模型文件不存在: {model_path}")
model = joblib.load(model_path)
print(f"  模型已加载: {model_path}")

print("[3/5] 执行预测并反归一化...")
# 预测标准化后的输出
Y_train_pred_scaled = model.predict(X_train_scaled)
Y_test_pred_scaled = model.predict(X_test_scaled)
# 反归一化到原始尺度
Y_train_pred = scaler_Y.inverse_transform(Y_train_pred_scaled)
Y_test_pred = scaler_Y.inverse_transform(Y_test_pred_scaled)

print("[4/5] 计算误差指标...")


def add_error_columns(df, true_col, pred_col, prefix):
    """为 DataFrame 添加绝对误差和相对误差列"""
    abs_err = np.abs(df[true_col] - df[pred_col])
    rel_err = (abs_err / (np.abs(df[true_col]) + 1e-10)) * 100
    df[f'AbsError_{prefix}'] = abs_err
    df[f'RelError_{prefix}_%'] = rel_err
    return df


# 构建训练集 DataFrame
train_df = pd.DataFrame({
    'Dataset': 'train',
    'Original_Index': np.arange(len(Y_train_orig)),
    'True_PL': Y_train_orig[:, 0],
    'Pred_PL': Y_train_pred[:, 0],
    'True_ME': Y_train_orig[:, 1],
    'Pred_ME': Y_train_pred[:, 1],
})
train_df = add_error_columns(train_df, 'True_PL', 'Pred_PL', 'PL')
train_df = add_error_columns(train_df, 'True_ME', 'Pred_ME', 'ME')

# 构建测试集 DataFrame
test_df = pd.DataFrame({
    'Dataset': 'test',
    'Original_Index': np.arange(len(Y_test_orig)),
    'True_PL': Y_test_orig[:, 0],
    'Pred_PL': Y_test_pred[:, 0],
    'True_ME': Y_test_orig[:, 1],
    'Pred_ME': Y_test_pred[:, 1],
})
test_df = add_error_columns(test_df, 'True_PL', 'Pred_PL', 'PL')
test_df = add_error_columns(test_df, 'True_ME', 'Pred_ME', 'ME')

# 合并全部数据
all_df = pd.concat([train_df, test_df], ignore_index=True)

print("[5/5] 保存到 Excel...")
output_path = Path(OUTPUT_EXCEL)
output_path.parent.mkdir(parents=True, exist_ok=True)

# 使用 openpyxl 引擎写入（需要安装 openpyxl）
try:
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # 主数据表：全部预测值
        all_df.to_excel(writer, sheet_name='All_Predictions', index=False)

        # 可选：按数据集分两个 sheet
        train_df.to_excel(writer, sheet_name='Train_Set', index=False)
        test_df.to_excel(writer, sheet_name='Test_Set', index=False)

        # 汇总统计表
        summary = []
        for dataset in ['train', 'test']:
            subset = all_df[all_df['Dataset'] == dataset]
            summary.append({
                'Dataset': dataset,
                'Samples': len(subset),
                'MAE_PL': subset['AbsError_PL'].mean(),
                'MAE_ME': subset['AbsError_ME'].mean(),
                'MRE_PL_%': subset['RelError_PL_%'].mean(),
                'MRE_ME_%': subset['RelError_ME_%'].mean(),
                'R2_PL': 1 - (subset['AbsError_PL'] ** 2).sum() / (
                            (subset['True_PL'] - subset['True_PL'].mean()) ** 2).sum(),
                'R2_ME': 1 - (subset['AbsError_ME'] ** 2).sum() / (
                            (subset['True_ME'] - subset['True_ME'].mean()) ** 2).sum(),
            })
        pd.DataFrame(summary).to_excel(writer, sheet_name='Summary', index=False)

    print(f"✓ 预测结果已导出: {output_path}")
    print(f"  包含 sheets: 'All_Predictions', 'Train_Set', 'Test_Set', 'Summary'")
except ImportError:
    print("警告: openpyxl 未安装，尝试使用 xlsxwriter 引擎...")
    with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
        all_df.to_excel(writer, sheet_name='All_Predictions', index=False)
        train_df.to_excel(writer, sheet_name='Train_Set', index=False)
        test_df.to_excel(writer, sheet_name='Test_Set', index=False)
        # 汇总表略（避免复杂）
    print(f"✓ 已使用 xlsxwriter 导出，缺少汇总表。建议安装 openpyxl: pip install openpyxl")

print("\n导出完成！")
print(f"文件位置: {output_path.absolute()}")