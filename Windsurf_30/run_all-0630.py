"""
run_all.py - 一键运行：数据准备 → 预处理 → 自动训练 → 预测GUI
"""

import sys
import os
import subprocess

def run_command(cmd, description):
    print(f"\n▶ {description}")
    try:
        subprocess.run(cmd, check=True)
        print(f"✅ {description} 完成")
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} 失败: {e}")
        sys.exit(1)

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 一键运行：数据准备 → 预处理 → 自动训练 → 预测GUI")
    print("   训练模式: 自动搜索全部候选结构 (21个)")
    print("   输入范围: θ:±180°, ψ:±180°, T:0~2000K, Re:0~1e7")
    print("="*60 + "\n")

    # 1. 准备原始数据（检查 data.txt 或 data.csv，生成示例）
    run_command(
        [sys.executable, 'prepare_data.py', '--overwrite', '--output_dir', 'prepared_data'],
        "数据准备 (prepare_data.py)"
    )

    # 2. 预处理（指数过滤、异常剔除、标准化、分层划分）
    run_command(
        [sys.executable, 'preprocess_data.py',
         '--input_dir', 'prepared_data',
         '--output_dir', 'preprocessed_data'],
        "数据预处理 (preprocess_data.py)"
    )

    # 3. 训练模型（自动搜索最优结构）
    run_command(
        [sys.executable, 'train_mlp_compare.py',
         '--data-dir', 'preprocessed_data',
         '--output-dir', 'model_training',
         '--top-n', '3'],
        "训练MLP模型 (train_mlp_compare.py)"
    )

    # 4. 启动GUI
    print("\n[4/4] 启动预测GUI...")
    import mlp_predictor_gui
    mlp_predictor_gui.run_gui()