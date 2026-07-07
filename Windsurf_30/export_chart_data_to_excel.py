"""
export_chart_data_to_excel.py - 数据汇总导出（最终优化版）

核心定位：
全项目数据汇总中枢，批量归集其余8套脚本的核心输出数据，
一键导出多工作表Excel文件，为论文制表、数据校验提供便捷支撑。

优化内容：
- 增加异常捕获，单个文件缺失不影响整体导出
- 工作表名称自动清理非法字符并限制长度≤31
- Excel写入增加重试机制（处理文件占用）
- 统一使用 Path 对象
- 增加数据收集状态汇总打印
- 统一从 data_utils 导入 to_serializable
"""

import json
import re
import time
from pathlib import Path
from typing import Dict, Union

import numpy as np
import pandas as pd

from data_utils import set_global_seed, to_serializable


def sanitize_sheet_name(name: str) -> str:
    sanitized = re.sub(r'[\\/*?:\[\]]', '_', name)
    if len(sanitized) > 31:
        sanitized = sanitized[:28] + '...'
    return sanitized


def safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as e:
        print(f"      警告: 读取 {path} 失败: {e}")
    return pd.DataFrame()


def safe_read_json(path: Path) -> Dict:
    try:
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception as e:
        print(f"      警告: 读取 {path} 失败: {e}")
    return {}


def collect_mlp_comparison_data(model_dir: Union[str, Path]) -> pd.DataFrame:
    path = Path(model_dir) / 'model_comparison.csv'
    return safe_read_csv(path)


def collect_training_summary(model_dir: Union[str, Path]) -> Dict:
    path = Path(model_dir) / 'training_summary.json'
    data = safe_read_json(path)
    if not data:
        return {}
    result = {}
    best = data.get('best_model', {})
    if best:
        result['best_model'] = pd.DataFrame([{
            '结构': best.get('structure', ''),
            '结构字符串': best.get('structure_string', ''),
            '收敛状态': best.get('converged', False),
            '迭代次数': best.get('n_iterations', 0),
            '最终损失': best.get('final_loss', 0),
            '训练R2_PL': best.get('train_metrics', {}).get('R2_PL', 0),
            '训练R2_ME': best.get('train_metrics', {}).get('R2_ME', 0),
            '测试R2_PL': best.get('test_metrics', {}).get('R2_PL', 0),
            '测试R2_ME': best.get('test_metrics', {}).get('R2_ME', 0),
            '训练RMSE_PL': best.get('train_metrics', {}).get('RMSE_PL', 0),
            '训练RMSE_ME': best.get('train_metrics', {}).get('RMSE_ME', 0),
            '测试RMSE_PL': best.get('test_metrics', {}).get('RMSE_PL', 0),
            '测试RMSE_ME': best.get('test_metrics', {}).get('RMSE_ME', 0)
        }])
    config = data.get('training_config', {})
    adaptive_params = config.get('adaptive_params', {})
    fixed_params = config.get('fixed_params', {})
    result['training_config'] = pd.DataFrame([{
        '样本量_训练': config.get('n_train_samples', 0),
        '样本量_测试': config.get('n_test_samples', 0),
        '候选结构数': config.get('n_candidate_structures', 0),
        '输入维度': config.get('input_dim', 0),
        '输出维度': config.get('output_dim', 0),
        '批量大小': adaptive_params.get('batch_size', 'auto'),
        '验证集比例': adaptive_params.get('validation_fraction', 0.1),
        '正则化系数(alpha)': adaptive_params.get('alpha', 0.001),
        '最大迭代次数': adaptive_params.get('max_iter', 2000),
        '早停耐心值': adaptive_params.get('n_iter_no_change', 50),
        '初始学习率': adaptive_params.get('learning_rate_init', 0.001),
        '激活函数': fixed_params.get('activation', 'relu'),
        '求解器': fixed_params.get('solver', 'adam'),
        '学习率调度': fixed_params.get('learning_rate', 'adaptive'),
        '随机种子': fixed_params.get('random_state', 42)
    }])
    criteria = data.get('selection_criteria', {})
    result['selection_criteria'] = pd.DataFrame([{
        '策略': criteria.get('strategy', '三级筛选'),
        '第一级': criteria.get('level1', 'PL测试R²最高的前N个'),
        '第二级': criteria.get('level2', '优先收敛模型'),
        '第三级': criteria.get('level3', '最后选ME测试R²最高的')
    }])
    all_models = data.get('all_models_summary', [])
    if all_models:
        result['all_models_top10'] = pd.DataFrame(all_models[:10])
    return result


def collect_validation_metrics(val_dir: Union[str, Path]) -> Dict:
    path = Path(val_dir) / 'validation_metrics.json'
    data = safe_read_json(path)
    if not data:
        return {}
    result = {}
    for set_name in ['train', 'test']:
        metrics = data.get(set_name, {})
        if metrics:
            result[f'{set_name}_metrics'] = pd.DataFrame([{
                'R2_global': metrics.get('R2_global', 0),
                'R2_PL': metrics.get('R2_PL', 0),
                'R2_ME': metrics.get('R2_ME', 0),
                'RMSE_PL': metrics.get('RMSE_PL', 0),
                'RMSE_ME': metrics.get('RMSE_ME', 0),
                'MAE_PL': metrics.get('MAE_PL', 0),
                'MAE_ME': metrics.get('MAE_ME', 0),
                'MRE_PL': metrics.get('MRE_PL', 0),
                'MRE_ME': metrics.get('MRE_ME', 0)
            }])
    for set_name in ['train_stratified', 'test_stratified']:
        strata = data.get(set_name, [])
        if strata:
            sheet_name = set_name.replace('_', '_')
            result[sheet_name] = pd.DataFrame(strata)
    return result


def collect_pareto_data(opt_dir: Union[str, Path]) -> pd.DataFrame:
    path = Path(opt_dir) / 'pareto_solutions.csv'
    return safe_read_csv(path)


def collect_recommended_solutions(opt_dir: Union[str, Path]) -> pd.DataFrame:
    path = Path(opt_dir) / 'recommended_solutions.csv'
    return safe_read_csv(path)


def collect_fitting_data(fit_dir: Union[str, Path]) -> Dict:
    params_path = Path(fit_dir) / 'fitting_parameters.json'
    data_path = Path(fit_dir) / 'fitting_data.csv'
    result = {}
    params = safe_read_json(params_path)
    if params:
        forward = params.get('forward_fit', {})
        if forward.get('success', False):
            fwd_params = forward.get('parameters', {})
            result['forward_fit_details'] = pd.DataFrame([{
                '模型': forward.get('model', ''),
                'R2': forward.get('r2', 0),
                '合格': forward.get('qualified', False),
                'a': fwd_params.get('a', 0),
                'b': fwd_params.get('b', 0),
                'c': fwd_params.get('c', 0)
            }])
        else:
            result['forward_fit_details'] = pd.DataFrame([{
                '模型': forward.get('model', ''),
                'R2': forward.get('r2', 0),
                '合格': False,
                'a': None, 'b': None, 'c': None
            }])
        reverse = params.get('reverse_fit', {})
        if reverse.get('success', False):
            rev_params = reverse.get('parameters', {})
            result['reverse_fit_details'] = pd.DataFrame([{
                '模型': reverse.get('model', ''),
                'R2': reverse.get('r2', 0),
                '合格': reverse.get('qualified', False),
                'd': rev_params.get('d', 0),
                'e': rev_params.get('e', 0),
                'f': rev_params.get('f', 0)
            }])
        else:
            result['reverse_fit_details'] = pd.DataFrame([{
                '模型': reverse.get('model', ''),
                'R2': reverse.get('r2', 0),
                '合格': False,
                'd': None, 'e': None, 'f': None
            }])
    if data_path.exists():
        result['fitting_data'] = safe_read_csv(data_path)
    return result


def collect_preprocessing_statistics(data_dir: Union[str, Path]) -> Dict:
    path = Path(data_dir) / 'preprocessing_report.json'
    data = safe_read_json(path)
    if not data:
        return {}
    result = {}
    sample_counts = data.get('sample_counts', {})
    if sample_counts:
        result['basic_stats'] = pd.DataFrame([{
            '原始样本数': sample_counts.get('original_samples', 0),
            '指数过滤后': sample_counts.get('after_exp_filter', 0),
            '指数剔除数': sample_counts.get('exp_removed', 0),
            '异常剔除后': sample_counts.get('after_outlier_filter', 0),
            '异常剔除数': sample_counts.get('outlier_removed', 0),
            '总剔除数': sample_counts.get('total_removed', 0),
            '最终样本数': sample_counts.get('final_samples', 0),
            '训练样本数': sample_counts.get('train_samples', 0),
            '测试样本数': sample_counts.get('test_samples', 0)
        }])
    exp_analysis = data.get('exponential_analysis', {})
    if exp_analysis:
        exp_fit = exp_analysis.get('exponential_fit', {})
        exp_filter = exp_analysis.get('filtering', {})
        result['exponential_analysis'] = pd.DataFrame([{
            '拟合成功': exp_fit.get('success', False),
            '合格(R²≥阈值)': exp_fit.get('qualified', False),
            'R2': exp_fit.get('r2', 0),
            '参数_a': exp_fit.get('params', {}).get('a', 0),
            '参数_b': exp_fit.get('params', {}).get('b', 0),
            '参数_c': exp_fit.get('params', {}).get('c', 0),
            '过滤方法': exp_filter.get('method', ''),
            '残差均值': exp_filter.get('residual_mean', 0),
            '残差标准差': exp_filter.get('residual_std', 0),
            '阈值': exp_filter.get('threshold', 0),
            '有效样本数': exp_filter.get('valid_samples', 0),
            '剔除样本数': exp_filter.get('removed_samples', 0),
            '剔除比例': exp_filter.get('removed_ratio', 0)
        }])
    outlier_stats = data.get('outlier_statistics', {})
    if outlier_stats:
        result['outlier_statistics'] = pd.DataFrame([{
            '输入特征异常(3σ)': outlier_stats.get('input_3sigma_count', 0),
            '目标变量异常(IQR)': outlier_stats.get('target_iqr_count', 0)
        }])
    std_params = data.get('standardization', {})
    if std_params:
        x_mean = std_params.get('X_mean', [])
        x_std = std_params.get('X_std', [])
        y_mean = std_params.get('Y_mean', [])
        y_std = std_params.get('Y_std', [])
        result['standardization'] = pd.DataFrame({
            '特征': ['pitch', 'yaw', 'T', 'Re', 'PL', 'ME'],
            '均值': x_mean + y_mean,
            '标准差': x_std + y_std
        })
    used_params = data.get('parameters_used', {})
    if used_params:
        result['used_parameters'] = pd.DataFrame([{
            'R2阈值': used_params.get('r2_threshold', 0),
            '残差σ倍数': used_params.get('residual_sigma', 0),
            '跳过过滤': used_params.get('skip_exp_filter', False)
        }])
    return result


def collect_optimal_structure(model_dir: Union[str, Path]) -> pd.DataFrame:
    path = Path(model_dir) / 'optimal_structure.json'
    data = safe_read_json(path)
    if not data:
        return pd.DataFrame()
    return pd.DataFrame([{
        '结构字符串': data.get('structure_string', ''),
        '输入维度': data.get('architecture', {}).get('input_dim', 0),
        '隐藏层': str(data.get('architecture', {}).get('hidden_layers', [])),
        '输出维度': data.get('architecture', {}).get('output_dim', 0),
        '总参数量': data.get('total_params', 0),
        '测试R2_PL': data.get('performance', {}).get('test_R2_PL', 0),
        '测试R2_ME': data.get('performance', {}).get('test_R2_ME', 0),
        '收敛': data.get('performance', {}).get('converged', False),
        '迭代次数': data.get('performance', {}).get('n_iterations', 0)
    }])


def create_excel_sheets(excel_path: Path, data_dict: Dict[str, pd.DataFrame]) -> None:
    if not data_dict:
        try:
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                desc_df = pd.DataFrame({
                    '说明': ['未找到任何项目数据，请确保先运行以下脚本：',
                           '1. prepare_data.py',
                           '2. preprocess_data.py',
                           '3. train_mlp_compare.py',
                           '4. mlp_prediction_analysis.py',
                           '5. mopso_optimize.py',
                           '6. exp_fit_pl_me.py']
                })
                desc_df.to_excel(writer, sheet_name='说明', index=False)
            print(f"      无数据，已创建说明工作表")
        except Exception as e:
            print(f"      创建Excel文件失败: {e}")
        return
    max_retries = 3
    for attempt in range(max_retries):
        try:
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                for sheet_name, df in data_dict.items():
                    if df.empty:
                        continue
                    safe_name = sanitize_sheet_name(sheet_name)
                    df.to_excel(writer, sheet_name=safe_name, index=False)
                    print(f"      已创建工作表: {safe_name}")
            return
        except PermissionError:
            if attempt < max_retries - 1:
                print(f"      文件被占用，等待1秒后重试 ({attempt+1}/{max_retries})...")
                time.sleep(1)
            else:
                print(f"      错误: 无法写入文件，请关闭可能打开的 {excel_path}")
                raise
        except Exception as e:
            print(f"      创建Excel文件时出错: {e}")
            raise


def export_chart_data_to_excel(output_file: str = './project_summary.xlsx',
                               model_dir: str = './model_training',
                               val_dir: str = './validation_results',
                               opt_dir: str = './optimization_results',
                               fit_dir: str = './fitting_results',
                               data_dir: str = './preprocessed_data') -> str:
    print("=" * 60)
    print("数据汇总导出: export_chart_data_to_excel.py (最终优化版)")
    print("=" * 60)
    set_global_seed(42)
    print("[1/2] 随机种子已固定为42")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print("[2/2] 正在收集项目数据...")
    excel_sheets = {}
    collection_status = {}

    print("    收集MLP模型对比数据...")
    df = collect_mlp_comparison_data(model_dir)
    if not df.empty:
        excel_sheets['MLP模型对比'] = df
        collection_status['MLP模型对比'] = f"{len(df)}行"
    else:
        collection_status['MLP模型对比'] = "无数据"

    print("    收集训练总结数据...")
    train_summary = collect_training_summary(model_dir)
    for name, df_sub in train_summary.items():
        if not df_sub.empty:
            sheet_key = f'训练_{name}'
            excel_sheets[sheet_key] = df_sub
            collection_status[sheet_key] = f"{len(df_sub)}行"
    if not train_summary:
        collection_status['训练总结'] = "无数据"

    print("    收集验证指标数据...")
    val_data = collect_validation_metrics(val_dir)
    for name, df_sub in val_data.items():
        if not df_sub.empty:
            sheet_key = f'验证_{name}'
            excel_sheets[sheet_key] = df_sub
            collection_status[sheet_key] = f"{len(df_sub)}行"
    if not val_data:
        collection_status['验证指标'] = "无数据"

    print("    收集Pareto最优解集...")
    df = collect_pareto_data(opt_dir)
    if not df.empty:
        excel_sheets['Pareto最优解'] = df
        collection_status['Pareto最优解'] = f"{len(df)}行"
    else:
        collection_status['Pareto最优解'] = "无数据"

    print("    收集推荐工况数据...")
    df = collect_recommended_solutions(opt_dir)
    if not df.empty:
        excel_sheets['推荐工况'] = df
        collection_status['推荐工况'] = f"{len(df)}行"
    else:
        collection_status['推荐工况'] = "无数据"

    print("    收集PL-ME拟合数据...")
    fit_data = collect_fitting_data(fit_dir)
    for name, df_sub in fit_data.items():
        if not df_sub.empty:
            sheet_key = f'拟合_{name}'
            excel_sheets[sheet_key] = df_sub
            collection_status[sheet_key] = f"{len(df_sub)}行"
    if not fit_data:
        collection_status['拟合数据'] = "无数据"

    print("    收集预处理统计数据...")
    prep_data = collect_preprocessing_statistics(data_dir)
    for name, df_sub in prep_data.items():
        if not df_sub.empty:
            sheet_key = f'预处理_{name}'
            excel_sheets[sheet_key] = df_sub
            collection_status[sheet_key] = f"{len(df_sub)}行"
    if not prep_data:
        collection_status['预处理统计'] = "无数据"

    print("    收集最优模型结构...")
    df = collect_optimal_structure(model_dir)
    if not df.empty:
        excel_sheets['最优结构'] = df
        collection_status['最优结构'] = f"{len(df)}行"
    else:
        collection_status['最优结构'] = "无数据"

    print("\n数据收集汇总:")
    for key, status in collection_status.items():
        print(f"  - {key}: {status}")

    print(f"\n正在生成Excel文件: {output_path}...")
    create_excel_sheets(output_path, excel_sheets)

    description = f"""
项目数据汇总Excel文件说明（最终优化版）
================================
生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
工作表数量: {len(excel_sheets)}

工作表列表:
"""
    for i, sheet_name in enumerate(excel_sheets.keys(), 1):
        description += f"  {i}. {sheet_name}\n"

    description += f"""
数据来源:
  - MLP模型对比、训练总结: {model_dir}
  - 验证指标、分层误差: {val_dir}
  - Pareto解集、推荐工况: {opt_dir}
  - PL-ME拟合: {fit_dir}
  - 预处理统计: {data_dir}

使用说明:
  该Excel文件包含项目全流程核心数据，涵盖模型结构、训练参数、
  验证指标、Pareto前沿、拟合参数、预处理统计等，可直接用于论文制表、
  数据校验和结果分析。

增强内容（相比基础版）:
  - 异常处理: 缺失文件时跳过而非中断
  - 工作表名称自动清理非法字符
  - Excel写入增加重试机制
  - 训练总结展平超参数、筛选策略、最佳模型详情
  - 验证指标提取分层误差
  - 拟合参数包含完整a,b,c,d,e,f系数
  - 预处理统计包含指数分析、异常统计、标准化参数
  - 控制台输出数据收集状态汇总
"""
    desc_file = output_path.parent / 'excel_description.txt'
    try:
        with open(desc_file, 'w', encoding='utf-8') as f:
            f.write(description)
        print(f"说明文件已保存: {desc_file}")
    except Exception as e:
        print(f"保存说明文件失败: {e}")

    print("=" * 60)
    print("数据汇总导出完成!")
    print(f"输出文件: {output_path}")
    print(f"工作表数量: {len(excel_sheets)}")
    print("=" * 60)
    return str(output_path)


if __name__ == "__main__":
    output = export_chart_data_to_excel()
    print(f"\n导出完成: {output}")