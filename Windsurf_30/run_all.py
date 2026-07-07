#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键运行整个项目流水线（增强版，文件名 run.py）

新增功能：
- 支持 --skip-existing：跳过已成功完成的脚本（依赖标志文件）
- 支持 --scripts：自定义脚本列表（覆盖默认顺序）
- 支持 --start-from：从指定脚本开始执行
- 支持 --stop-after：执行到指定脚本后停止
- 改进实时输出缓冲，解决 Windows 下的行缓冲问题
- 捕获 SIGINT 信号，优雅终止子进程
- 执行前检查关键依赖（如 preprocessed_data 目录）
- 生成执行摘要报告
"""

import subprocess
import sys
import os
import argparse
import logging
import signal
import time
from pathlib import Path
from typing import List, Optional, Dict

# 默认脚本执行顺序（按依赖关系）
DEFAULT_SCRIPTS = [
    "prepare_data.py",
    "preprocess_data.py",
    "train_mlp_compare.py",
    "mlp_prediction_analysis.py",
    "mopso_optimize.py",
    "exp_fit_pl_me.py",
    "export_chart_data_to_excel.py",
    "generate_paper_figures.py",
    "plot_pl_me_structure_dual_axis.py",
    "plot_mlp_bar_charts.py"
]

# 为特定脚本添加额外参数
SCRIPT_ARGS = {
    "prepare_data.py": ["--overwrite"],   # 强制覆盖固定目录
}

# 每个脚本的超时时间（秒），None 表示无限制
SCRIPT_TIMEOUT = {
    # "mopso_optimize.py": 600,  # 优化可能较耗时，可单独设置
}

# 每个脚本成功后的标志文件（用于 --skip-existing）
SCRIPT_SUCCESS_FLAG = {
    "prepare_data.py": "./prepared_data/preparation_summary.json",
    "preprocess_data.py": "./preprocessed_data/preprocessing_report.json",
    "train_mlp_compare.py": "./model_training/training_summary.json",
    "mlp_prediction_analysis.py": "./validation_results/validation_metrics.json",
    "mopso_optimize.py": "./optimization_results/optimization_config.json",
    "exp_fit_pl_me.py": "./fitting_results/fitting_parameters.json",
    "export_chart_data_to_excel.py": "./project_summary.xlsx",
    "generate_paper_figures.py": "./figures/eda_figures_description.txt",
    "plot_pl_me_structure_dual_axis.py": "./figures/mlp_comparison_pressure_loss.png",
    "plot_mlp_bar_charts.py": "./figures/mlp_comparison_combined_objectives_bar.png"
}

DEFAULT_TIMEOUT = 300  # 默认超时5分钟

# 全局标志，用于信号处理
current_process = None
terminated = False


def signal_handler(sig, frame):
    """处理 Ctrl+C 信号，终止当前运行的子进程"""
    global terminated, current_process
    if terminated:
        return
    terminated = True
    logging.warning("\n收到中断信号，正在终止当前脚本...")
    if current_process and current_process.poll() is None:
        current_process.terminate()
        time.sleep(1)
        if current_process.poll() is None:
            current_process.kill()
    sys.exit(1)


def setup_logging(log_file: str = "pipeline.log", verbose: bool = False):
    """配置日志：同时输出到控制台和文件，统一使用 UTF-8 编码"""
    log_format = "%(asctime)s - %(levelname)s - %(message)s"
    level = logging.DEBUG if verbose else logging.INFO

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 清除已有处理器，避免重复
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # 控制台处理器
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(log_format))
    root_logger.addHandler(console)

    # 文件处理器（UTF-8 编码）
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(log_format))
        root_logger.addHandler(file_handler)

    return root_logger


def check_script_exists(script_name: str, script_dir: Path) -> bool:
    """检查脚本文件是否存在"""
    script_path = script_dir / script_name
    if not script_path.exists():
        logging.error(f"脚本文件不存在: {script_path}")
        return False
    return True


def check_dependencies(script_name: str) -> bool:
    """
    检查脚本执行前的关键依赖，避免因缺少必要文件而中途失败。
    可根据需要扩展。
    """
    if script_name == "preprocess_data.py":
        if not (Path("./prepared_data/X_prepared.npy").exists() and
                Path("./prepared_data/Y_prepared.npy").exists()):
            logging.error("preprocess_data.py 需要先运行 prepare_data.py 生成 prepared_data 目录")
            return False
    elif script_name == "train_mlp_compare.py":
        if not Path("./preprocessed_data/X_train_scaled.npy").exists():
            logging.error("train_mlp_compare.py 需要先运行 preprocess_data.py 生成 preprocessed_data 目录")
            return False
    elif script_name == "mopso_optimize.py":
        if not Path("./model_training/best_mlp_model.pkl").exists():
            logging.error("mopso_optimize.py 需要先运行 train_mlp_compare.py 生成模型文件")
            return False
    return True


def is_script_completed(script_name: str) -> bool:
    """检查脚本是否已成功执行过（通过检测标志文件）"""
    flag_path = SCRIPT_SUCCESS_FLAG.get(script_name)
    if flag_path is None:
        return False
    return Path(flag_path).exists()


def run_script(script_name: str, script_dir: Path, extra_args: list,
               timeout: int = None, skip_existing: bool = False) -> bool:
    """运行单个脚本，实时输出并处理编码错误"""
    global current_process

    # 断点续跑：如果已成功且启用跳过，则直接返回 True
    if skip_existing and is_script_completed(script_name):
        logging.info(f"✓ 跳过已完成脚本: {script_name} (标志文件存在)")
        return True

    # 依赖检查
    if not check_dependencies(script_name):
        return False

    script_path = script_dir / script_name
    cmd = [sys.executable, str(script_path)] + extra_args
    timeout_sec = timeout if timeout is not None else DEFAULT_TIMEOUT

    logging.info(f"开始运行: {script_name} (超时={timeout_sec if timeout_sec else '无限制'})")
    logging.debug(f"命令: {' '.join(cmd)}")

    try:
        # 使用 Popen 并强制 UTF-8 解码
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            encoding='utf-8',
            errors='replace'
        )
        current_process = proc

        # 实时输出到日志
        for line in proc.stdout:
            logging.info(f"[{script_name}] {line.rstrip()}")

        # 等待进程结束，带超时
        try:
            returncode = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            logging.error(f"脚本 {script_name} 执行超时 ({timeout_sec}秒)，已强制终止")
            return False
        finally:
            current_process = None

        if returncode != 0:
            logging.error(f"脚本 {script_name} 执行失败，返回码 {returncode}")
            return False
        else:
            logging.info(f"脚本 {script_name} 执行成功")
            return True

    except Exception as e:
        logging.exception(f"运行 {script_name} 时发生异常: {e}")
        return False


def generate_summary(results: Dict[str, bool]) -> None:
    """生成执行摘要"""
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    failed = total - passed
    logging.info("\n" + "=" * 70)
    logging.info("执行摘要")
    logging.info("=" * 70)
    for script, success in results.items():
        status = "✓" if success else "✗"
        logging.info(f"  {status} {script}")
    logging.info("-" * 70)
    logging.info(f"总计: {total} | 成功: {passed} | 失败: {failed}")
    if failed > 0:
        logging.warning("部分脚本执行失败，请检查日志。")
    else:
        logging.info("🎉 所有脚本执行成功！")
    logging.info("=" * 70)


def parse_arguments():
    parser = argparse.ArgumentParser(description="运行项目完整流水线")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="遇到错误时继续执行后续脚本（默认停止）")
    parser.add_argument("--skip-existing", action="store_true",
                        help="跳过已成功完成的脚本（通过检测输出标志文件）")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="输出详细调试信息")
    parser.add_argument("--log-file", type=str, default="pipeline.log",
                        help="日志文件路径（默认 pipeline.log）")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                        help=f"每个脚本的超时时间（秒，默认{DEFAULT_TIMEOUT}）")
    parser.add_argument("--script-dir", type=str, default=".",
                        help="脚本所在目录（默认当前目录）")
    parser.add_argument("--data-file", type=str, default=None,
                        help="原始数据文件路径（传递给 prepare_data.py，若不指定则自动查找）")
    parser.add_argument("--scripts", type=str, nargs="+",
                        help="自定义脚本列表（空格分隔，将覆盖默认顺序）")
    parser.add_argument("--start-from", type=str, default=None,
                        help="从指定脚本开始执行（包含该脚本）")
    parser.add_argument("--stop-after", type=str, default=None,
                        help="执行到指定脚本后停止（包含该脚本）")
    return parser.parse_args()


def main():
    args = parse_arguments()

    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    logger = setup_logging(log_file=args.log_file, verbose=args.verbose)

    script_dir = Path(args.script_dir).absolute()
    os.chdir(script_dir)
    logging.info(f"工作目录: {os.getcwd()}")

    # 检查原始数据文件（警告，不强制失败）
    if args.data_file:
        if not Path(args.data_file).exists():
            logging.error(f"指定的数据文件不存在: {args.data_file}")
            sys.exit(1)
    else:
        data_exists = (Path("data.txt").exists() or Path("data.csv").exists())
        if not data_exists:
            logging.warning("当前目录未找到 data.txt 或 data.csv，prepare_data.py 可能无法运行")

    # 确定脚本列表
    scripts = args.scripts if args.scripts else DEFAULT_SCRIPTS

    # 应用 start-from 和 stop-after 过滤
    if args.start_from:
        try:
            idx = scripts.index(args.start_from)
            scripts = scripts[idx:]
        except ValueError:
            logging.error(f"脚本 '{args.start_from}' 不在列表中，可用脚本: {scripts}")
            sys.exit(1)
    if args.stop_after:
        try:
            idx = scripts.index(args.stop_after)
            scripts = scripts[:idx+1]
        except ValueError:
            logging.error(f"脚本 '{args.stop_after}' 不在列表中，可用脚本: {scripts}")
            sys.exit(1)

    # 检查所有脚本是否存在
    missing_scripts = []
    for script in scripts:
        if not check_script_exists(script, script_dir):
            missing_scripts.append(script)
    if missing_scripts:
        logging.error(f"以下脚本缺失: {missing_scripts}")
        sys.exit(1)

    # 处理数据文件参数（若指定，则覆盖 prepare_data.py 的默认行为）
    if args.data_file:
        SCRIPT_ARGS["prepare_data.py"] = [str(Path(args.data_file).absolute())] + ["--overwrite"]

    # 执行流水线
    results = {}
    for script in scripts:
        extra = SCRIPT_ARGS.get(script, [])
        timeout = SCRIPT_TIMEOUT.get(script, args.timeout)

        success = run_script(script, script_dir, extra, timeout,
                             skip_existing=args.skip_existing)
        results[script] = success

        if not success and not args.continue_on_error:
            logging.error(f"流水线中断于 {script}，后续脚本不执行。")
            break
        elif not success and args.continue_on_error:
            logging.warning(f"脚本 {script} 执行失败，但继续执行后续脚本（--continue-on-error）")

    # 生成摘要
    generate_summary(results)

    # 根据总体结果设置退出码
    if any(not v for v in results.values() if v is not None):
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()