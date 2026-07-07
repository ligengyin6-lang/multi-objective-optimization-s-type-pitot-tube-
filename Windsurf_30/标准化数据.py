import numpy as np
import pandas as pd

# ======================
# 【关键】写对文件路径！
# 你的文件在 preprocessed_data 文件夹里
# ======================
path = "./preprocessed_data/"

# 读取 4 个标准化文件
x_train_scaled = np.load(path + "X_train_scaled.npy")
x_test_scaled  = np.load(path + "X_test_scaled.npy")
y_train_scaled = np.load(path + "Y_train_scaled.npy")
y_test_scaled  = np.load(path + "Y_test_scaled.npy")

# ======================
# 列名
# ======================
x_cols = ["alpha", "beta", "T", "P"]
y_cols = ["PL_std", "ME_std"]

# ======================
# 转表格
# ======================
df_train_x = pd.DataFrame(x_train_scaled, columns=x_cols)
df_test_x  = pd.DataFrame(x_test_scaled,  columns=x_cols)
df_train_y = pd.DataFrame(y_train_scaled, columns=y_cols)
df_test_y  = pd.DataFrame(y_test_scaled,  columns=y_cols)

df_train = pd.concat([df_train_x, df_train_y], axis=1)
df_test  = pd.concat([df_test_x,  df_test_y],  axis=1)

# ======================
# 导出 EXCEL
# ======================
with pd.ExcelWriter("标准化数据全导出.xlsx", engine="openpyxl") as writer:
    df_train.to_excel(writer, sheet_name="训练集_标准化", index=False)
    df_test.to_excel(writer,  sheet_name="测试集_标准化", index=False)

print("✅ 导出成功！文件：标准化数据全导出.xlsx")