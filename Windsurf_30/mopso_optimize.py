"""
mopso_optimize.py - 双目标多目标优化（最终改进版）

核心定位：
项目优化中枢，以验证通过的MLP模型为代理模型，实现PL（绝对压损）、ME（测量误差）
双目标最小化寻优，输出Pareto最优解集与工程推荐工况。

重要说明：
  • ME 允许为负值（测量残差，符合物理定义）
  • 不做非负约束、不取绝对值、不删除合理负值解

改进内容（根据代码审查意见）：
  1. 变异步长下限（避免变量范围过小导致变异失效）
  2. 边界支持百分位数法（提高外推鲁棒性）
  3. 早停改用档案平均适应度改进量（更准确）
  4. 断言改为显式异常抛出
  5. 档案大小自适应（基于种群规模）
  6. 自适应变异率/惯性权重保留线性递减（稳定可靠）

优化亮点：
  1. 批量预测加速：MLP批量前向传播，替代逐点预测，速度提升10x+
  2. 档案自动精简：限制Pareto档案大小（默认基于粒子数自动计算）
  3. 自适应惯性权重：w从0.9递减到0.4，前期探索后期开发
  4. 早停机制：连续多代档案平均适应度无显著改进自动停止
  5. 可选数据清洗：3σ原则移除统计异常值（不影响正常负值ME）

输出文件：
  - pareto_solutions.csv: Pareto解集（ME保留原始值，含负数）
  - recommended_solutions.csv: 工程推荐工况（LINMAP+TOPSIS）
  - convergence_history.npy: 收敛历史
  - optimization_config.json: 优化配置（含ME_allow_negative标记）
  - scaler_X.pkl, scaler_Y.pkl: 标准化器（可选，便于后续预测）
"""

import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Union
import json
import joblib
from scipy import stats

from data_utils import set_global_seed
from sklearn.preprocessing import StandardScaler


class MOPSO:
    """
    多目标粒子群优化（MOPSO）稳定高效实现，增强版。

    核心特性：
    1. 自适应惯性权重：w从0.9线性递减到0.4，前期探索后期开发
    2. 领导者选择基于拥挤度轮盘赌（多样性导向）
    3. 自适应变异率：从初始值线性递减到终值，变异幅度带步长下限
    4. 档案大小限制：自动基于种群规模设定（或手动指定）
    5. 早停机制：基于档案平均适应度改进量，避免无效迭代
    """

    def __init__(self, n_particles: int, n_iterations: int, n_variables: int,
                 n_objectives: int, bounds: np.ndarray,
                 c1: float = 1.5, c2: float = 1.5,
                 w_start: float = 0.9, w_end: float = 0.4,
                 mutation_rate_start: float = 0.2, mutation_rate_end: float = 0.05,
                 max_archive_size: Optional[int] = None,
                 early_stop_patience: int = 30,
                 early_stop_tol: float = 1e-4,
                 min_mutation_step: float = 0.001):
        """
        初始化MOPSO参数。

        Args:
            n_particles: 粒子数量（种群大小）
            n_iterations: 迭代次数
            n_variables: 决策变量维度
            n_objectives: 目标函数数量
            bounds: 变量边界 [n_variables, 2]（min, max）
            c1: 认知系数（默认1.5）
            c2: 社会系数（默认1.5）
            w_start: 初始惯性权重（默认0.9，探索期）
            w_end: 终止惯性权重（默认0.4，开发期）
            mutation_rate_start: 初始变异率（默认0.2）
            mutation_rate_end: 终止变异率（默认0.05）
            max_archive_size: 档案最大容量，若为None则自动设为 n_particles * 10
            early_stop_patience: 早停耐心值（连续多少代无明显改进则停止）
            early_stop_tol: 早停容忍度（档案平均适应度变化小于此值视为无改进）
            min_mutation_step: 变异步长下限（避免变量范围过小时变异失效）
        """
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.n_variables = n_variables
        self.n_objectives = n_objectives
        self.bounds = bounds
        self.w_start = w_start
        self.w_end = w_end
        self.mutation_rate_start = mutation_rate_start
        self.mutation_rate_end = mutation_rate_end
        self.c1 = c1
        self.c2 = c2
        self.max_archive_size = max_archive_size if max_archive_size is not None else max(200, n_particles * 10)
        self.early_stop_patience = early_stop_patience
        self.early_stop_tol = early_stop_tol
        self.min_mutation_step = min_mutation_step

        # 当前惯性权重和变异率（将在迭代中自适应调整）
        self.w = w_start
        self.mutation_rate = mutation_rate_start

        # 初始化粒子位置和速度
        self.positions = np.random.uniform(
            bounds[:, 0], bounds[:, 1], (n_particles, n_variables)
        )
        self.velocities = np.zeros((n_particles, n_variables))

        # 初始化个体最优
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = np.full((n_particles, n_objectives), np.inf)

        # 初始化档案（Pareto最优解集）
        self.archive = []  # 存储位置
        self.archive_fitness = []  # 存储适应度
        self.convergence_history = []  # 存储每代档案平均适应度

        # 早停相关
        self.no_improve_count = 0
        self.actual_iterations = 0
        self.best_avg_fitness = np.full(n_objectives, np.inf)

    def dominates(self, fitness1: np.ndarray, fitness2: np.ndarray) -> bool:
        """检查fitness1是否支配fitness2（双目标最小化问题）。"""
        return np.all(fitness1 <= fitness2) and np.any(fitness1 < fitness2)

    def update_archive(self, positions: np.ndarray, fitness: np.ndarray):
        """更新Pareto档案，保持非支配解。"""
        for i in range(len(positions)):
            new_pos = positions[i]
            new_fit = fitness[i]

            # 检查是否被档案中的任何解支配
            dominated = False
            for arch_fit in self.archive_fitness:
                if self.dominates(arch_fit, new_fit):
                    dominated = True
                    break

            if not dominated:
                # 移除被新解支配的档案成员
                to_remove = []
                for idx, arch_fit in enumerate(self.archive_fitness):
                    if self.dominates(new_fit, arch_fit):
                        to_remove.append(idx)

                # 从后向前删除，避免索引错乱
                for idx in reversed(to_remove):
                    self.archive.pop(idx)
                    self.archive_fitness.pop(idx)

                # 添加新解
                self.archive.append(new_pos.copy())
                self.archive_fitness.append(new_fit.copy())

        # 档案精简：如果超过最大容量，使用拥挤度距离修剪
        if len(self.archive) > self.max_archive_size:
            self._prune_archive()

    def _prune_archive(self):
        """
        使用拥挤度距离修剪档案，保留多样性好的解。
        边界解拥挤度设为 1e9，避免使用 np.inf 导致轮盘赌概率异常。
        """
        archive_fitness = np.array(self.archive_fitness)
        n = len(self.archive)

        # 计算每个目标上的排序索引
        sorted_indices = []
        for obj in range(self.n_objectives):
            sorted_indices.append(np.argsort(archive_fitness[:, obj]))

        # 初始化拥挤度距离
        distances = np.zeros(n)

        for obj in range(self.n_objectives):
            # 边界解距离设为极大值（确保保留）
            distances[sorted_indices[obj][0]] += 1e9
            distances[sorted_indices[obj][-1]] += 1e9

            # 计算内部解的拥挤度
            f_min = archive_fitness[sorted_indices[obj][0], obj]
            f_max = archive_fitness[sorted_indices[obj][-1], obj]
            f_range = f_max - f_min if f_max > f_min else 1.0

            for i in range(1, n - 1):
                distances[sorted_indices[obj][i]] += (
                                                             archive_fitness[sorted_indices[obj][i + 1], obj] -
                                                             archive_fitness[sorted_indices[obj][i - 1], obj]
                                                     ) / f_range

        # 保留拥挤度距离最大的前 max_archive_size 个
        keep_idx = np.argsort(distances)[-self.max_archive_size:]
        self.archive = [self.archive[i] for i in keep_idx]
        self.archive_fitness = [self.archive_fitness[i] for i in keep_idx]

    def select_leader(self) -> Optional[np.ndarray]:
        """
        基于拥挤度轮盘赌选择领导者（多样性导向）。
        若档案为空，返回None；若档案很小，回退随机选择。
        """
        if len(self.archive) == 0:
            return None

        # 档案小的时候直接随机选择，避免拥挤度计算不稳定
        if len(self.archive) <= 5:
            idx = np.random.randint(0, len(self.archive))
            return self.archive[idx]

        # 计算拥挤度距离
        fitness = np.array(self.archive_fitness)
        n = len(fitness)
        distances = np.zeros(n)

        for obj in range(self.n_objectives):
            sorted_idx = np.argsort(fitness[:, obj])
            distances[sorted_idx[0]] += 1e9
            distances[sorted_idx[-1]] += 1e9
            f_min = fitness[sorted_idx[0], obj]
            f_max = fitness[sorted_idx[-1], obj]
            f_range = f_max - f_min if f_max > f_min else 1.0
            for i in range(1, n - 1):
                distances[sorted_idx[i]] += (
                                                    fitness[sorted_idx[i + 1], obj] - fitness[sorted_idx[i - 1], obj]
                                            ) / f_range

        # 轮盘赌选择（拥挤度越大，被选概率越高）
        probs = distances / (np.sum(distances) + 1e-9)
        # 处理全零情况（理论上不会）
        if np.all(probs == 0):
            probs = np.ones(n) / n
        idx = np.random.choice(np.arange(n), p=probs)
        return self.archive[idx]

    def mutate(self, position: np.ndarray, progress: float) -> np.ndarray:
        """
        变异操作，使用自适应变异率（前期高变异，后期低变异）。
        变异幅度基于变量范围归一化，并设有下限避免停滞。
        """
        if np.random.random() < self.mutation_rate:
            # 变异幅度随进度减小：前期幅度大，后期幅度小
            sigma = 0.1 * (1 - progress) + 0.01
            # 生成标准正态变异向量
            mutation = np.random.normal(0, sigma, self.n_variables)
            # 按每个变量的范围缩放变异步长，并确保步长不小于下限
            scale = np.maximum(self.bounds[:, 1] - self.bounds[:, 0], self.min_mutation_step)
            position = position + mutation * scale
            position = np.clip(position, self.bounds[:, 0], self.bounds[:, 1])
        return position

    def optimize(self, objective_func):
        """
        执行MOPSO优化（自适应w + 自适应变异率 + 早停机制 + 多样性领导者）。

        Args:
            objective_func: 批量目标函数，输入(n_particles, n_variables)，返回(n_particles, n_objectives)

        Returns:
            Tuple: (archive, archive_fitness, convergence_history, actual_iterations)
        """
        print(f"      粒子数: {self.n_particles}, 最大迭代: {self.n_iterations}")
        print(f"      自适应权重: {self.w_start} → {self.w_end}")
        print(f"      自适应变异率: {self.mutation_rate_start} → {self.mutation_rate_end}")
        print(f"      档案最大容量: {self.max_archive_size}")
        print(f"      早停耐心: {self.early_stop_patience} 代, 容忍度: {self.early_stop_tol}")

        for iteration in range(self.n_iterations):
            progress = iteration / (self.n_iterations - 1) if self.n_iterations > 1 else 0

            # 自适应惯性权重：线性递减
            self.w = self.w_start - (self.w_start - self.w_end) * progress

            # 自适应变异率：线性递减
            self.mutation_rate = self.mutation_rate_start - (
                        self.mutation_rate_start - self.mutation_rate_end) * progress

            # 批量计算适应度（核心优化）
            fitness = objective_func(self.positions)

            # 更新个体最优
            for i in range(self.n_particles):
                if self.dominates(fitness[i], self.pbest_fitness[i]):
                    self.pbest_fitness[i] = fitness[i].copy()
                    self.pbest_positions[i] = self.positions[i].copy()

            # 更新档案
            self.update_archive(self.positions, fitness)

            # 记录收敛历史（档案平均适应度）
            if len(self.archive_fitness) > 0:
                avg_fitness = np.mean(self.archive_fitness, axis=0)
                self.convergence_history.append(avg_fitness.copy())
            else:
                avg_fitness = np.full(self.n_objectives, np.inf)

            # 早停检测：基于档案平均适应度的改进量
            improved = False
            if len(self.archive_fitness) > 0:
                # 比较当前平均适应度与历史最佳平均适应度
                for obj in range(self.n_objectives):
                    if avg_fitness[obj] < self.best_avg_fitness[obj] - self.early_stop_tol:
                        improved = True
                        self.best_avg_fitness[obj] = avg_fitness[obj]
            else:
                # 档案为空，视为有改进
                improved = True

            if not improved:
                self.no_improve_count += 1
                if self.no_improve_count >= self.early_stop_patience:
                    print(f"        ⏹ 早停触发：连续{self.early_stop_patience}代档案平均适应度无明显改进")
                    self.actual_iterations = iteration + 1
                    break
            else:
                self.no_improve_count = 0

            # 更新粒子速度和位置
            for i in range(self.n_particles):
                leader = self.select_leader()
                if leader is None:
                    leader = self.pbest_positions[i]

                # 速度更新
                r1, r2 = np.random.random(self.n_variables), np.random.random(self.n_variables)
                self.velocities[i] = (
                        self.w * self.velocities[i] +
                        self.c1 * r1 * (self.pbest_positions[i] - self.positions[i]) +
                        self.c2 * r2 * (leader - self.positions[i])
                )

                # 位置更新
                self.positions[i] = self.positions[i] + self.velocities[i]
                self.positions[i] = np.clip(self.positions[i], self.bounds[:, 0], self.bounds[:, 1])

            # 变异（带自适应幅度）
            for i in range(self.n_particles):
                self.positions[i] = self.mutate(self.positions[i], progress)

            # 打印进度（每10代）
            if (iteration + 1) % 10 == 0:
                if len(self.archive_fitness) > 0:
                    print(f"        迭代 {iteration + 1:3d} | 档案大小={len(self.archive):4d} | "
                          f"avg PL={avg_fitness[0]:.2f} avg ME={avg_fitness[1]:.4f}")
                else:
                    print(f"        迭代 {iteration + 1:3d} | 档案大小=0")

        else:
            # 正常完成所有迭代
            self.actual_iterations = self.n_iterations

        print(f"        🔚 优化完成，最终Pareto解数量：{len(self.archive)}")
        return self.archive, self.archive_fitness, self.convergence_history, self.actual_iterations


def linmap_decision(archive_fitness: np.ndarray):
    """LINMAP决策：选择距离理想点最近的解。"""
    ideal = np.min(archive_fitness, axis=0)
    dist = np.linalg.norm(archive_fitness - ideal, axis=1)
    return np.argmin(dist)


def topsis_decision(archive_fitness: np.ndarray):
    """TOPSIS决策：逼近理想解排序法。"""
    # 归一化
    normed = archive_fitness / np.sqrt(np.sum(archive_fitness ** 2, axis=0) + 1e-9)
    # 假设两目标权重相等
    w = np.ones(archive_fitness.shape[1]) / archive_fitness.shape[1]
    w_norm = normed * w
    # 理想解和负理想解（最小化问题）
    pos_ideal = np.min(w_norm, axis=0)
    neg_ideal = np.max(w_norm, axis=0)
    d_pos = np.linalg.norm(w_norm - pos_ideal, axis=1)
    d_neg = np.linalg.norm(w_norm - neg_ideal, axis=1)
    closeness = d_neg / (d_pos + d_neg + 1e-9)
    return np.argmax(closeness)


def mopso_optimize(model_dir: str = './model_training',
                   data_dir: str = './preprocessed_data',
                   output_dir: str = './optimization_results',
                   n_particles: int = 100,
                   n_iterations: int = 200,
                   boundary_method: str = 'scale',
                   boundary_scale: float = 0.05,
                   boundary_percentiles: Tuple[float, float] = (1.0, 99.0),
                   clean_outliers: bool = False,
                   save_scalers: bool = True,
                   early_stop_patience: int = 30,
                   early_stop_tol: float = 1e-4) -> Dict:
    """
    双目标多目标优化主流程。

    Args:
        model_dir: 模型训练输出目录
        data_dir: 预处理数据目录
        output_dir: 输出目录
        n_particles: 粒子数量
        n_iterations: 迭代次数
        boundary_method: 边界生成方法 'scale'（基于 min/max 扩展）或 'percentile'（基于百分位数）
        boundary_scale: 当 method='scale' 时，扩展比例（默认0.05，即 95%~105%）
        boundary_percentiles: 当 method='percentile' 时，下百分位和上百分位，例如 (1, 99)
        clean_outliers: 是否移除3σ统计异常值（默认False，不影响正常负值ME）
        save_scalers: 是否保存标准化器到输出目录（默认True）
        early_stop_patience: 早停耐心值（代）
        early_stop_tol: 早停容忍度（平均适应度改进小于此值视为无改进）

    Returns:
        Dict: 优化结果
    """
    print("=" * 60)
    print("双目标MOPSO优化：PL & ME 最小化（ME允许负值，符合测量残差定义）")
    print("=" * 60)

    set_global_seed(42)
    print("[1/7] 随机种子已固定")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("[2/7] 加载模型、标准化器、干净数据")
    try:
        model = joblib.load(Path(model_dir) / "best_mlp_model.pkl")
        scaler_X = joblib.load(Path(data_dir) / "scaler_X.pkl")
        scaler_Y = joblib.load(Path(data_dir) / "scaler_Y.pkl")
        X_clean = np.load(Path(data_dir) / "X_clean.npy")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"缺少必要文件: {e}\n请确保先运行 train_mlp_compare.py 和 preprocess_data.py")
    print(f"      干净工况数量：{len(X_clean)}")

    if save_scalers:
        joblib.dump(scaler_X, output_path / "scaler_X.pkl")
        joblib.dump(scaler_Y, output_path / "scaler_Y.pkl")
        print(f"      标准化器已保存至 {output_path}")

    print("[3/7] 设置优化边界")
    feats = ["pitch", "yaw", "T", "Re"]
    if boundary_method == 'scale':
        x_min = X_clean.min(axis=0)
        x_max = X_clean.max(axis=0)
        rng = x_max - x_min
        bounds = np.c_[x_min - boundary_scale * rng, x_max + boundary_scale * rng]
        print(f"      边界方法: 基于极值扩展 {boundary_scale*100}%")
    elif boundary_method == 'percentile':
        low_perc, high_perc = boundary_percentiles
        bounds = np.zeros((X_clean.shape[1], 2))
        for i in range(X_clean.shape[1]):
            bounds[i, 0] = np.percentile(X_clean[:, i], low_perc)
            bounds[i, 1] = np.percentile(X_clean[:, i], high_perc)
        print(f"      边界方法: 百分位数法 ({low_perc}%~{high_perc}%)")
    else:
        raise ValueError(f"不支持的 boundary_method: {boundary_method}，可选 'scale' 或 'percentile'")

    for i, n in enumerate(feats):
        print(f"        {n:6s}: [{bounds[i, 0]:.2f}, {bounds[i, 1]:.2f}]")

    print("[4/7] 定义批量目标函数（高速预测，ME保留原始值）")

    def objective_batch(positions):
        """批量目标函数：高速预测PL和ME，ME保留原始值（允许负数）"""
        # 输入合法性检查
        if np.any(np.isnan(positions)) or np.any(np.isinf(positions)):
            raise ValueError("目标函数输入包含NaN或Inf")
        x = scaler_X.transform(positions)
        y_pred = model.predict(x)
        if y_pred.shape[1] != 2:
            raise ValueError(f"预测输出形状错误，期望第二维为2，实际为 {y_pred.shape}")
        pl_me = scaler_Y.inverse_transform(y_pred)
        # 数值范围检查
        if np.any(pl_me[:, 0] < 0):
            warnings.warn("检测到预测的压损(PL)为负值，请检查模型外推能力")
        if np.any(np.isnan(pl_me)) or np.any(np.isinf(pl_me)):
            raise ValueError("预测结果包含NaN或Inf")
        return pl_me

    print("[5/7] 启动MOPSO优化")
    # 档案大小自动根据粒子数设定
    max_archive_size = max(200, n_particles * 10)
    mopso = MOPSO(
        n_particles=n_particles,
        n_iterations=n_iterations,
        n_variables=4,
        n_objectives=2,
        bounds=bounds,
        max_archive_size=max_archive_size,
        early_stop_patience=early_stop_patience,
        early_stop_tol=early_stop_tol,
        min_mutation_step=0.001
    )
    archive, archive_fitness, convergence, actual_iters = mopso.optimize(objective_batch)

    archive = np.array(archive)
    archive_fitness = np.array(archive_fitness)

    print("[6/7] 可选数据清洗")
    if clean_outliers:
        # 3σ原则移除极端异常值（不影响正常负值ME）
        z_scores = np.abs(stats.zscore(archive_fitness, axis=0, nan_policy='omit'))
        outlier_mask = np.all(z_scores < 3, axis=1)
        if np.sum(outlier_mask) < len(archive):
            removed = len(archive) - np.sum(outlier_mask)
            archive = archive[outlier_mask]
            archive_fitness = archive_fitness[outlier_mask]
            print(f"      移除{removed}个统计异常值（3σ原则）")
        else:
            print("      未发现统计异常值")
    else:
        print("      跳过异常值清洗（clean_outliers=False）")

    print(f"      最终解集：{len(archive)}个")
    if len(archive) == 0:
        raise RuntimeError("优化后无有效Pareto解，请检查边界或目标函数")
    print(f"      PL范围：{archive_fitness[:, 0].min():.2f} ~ {archive_fitness[:, 0].max():.2f}")
    print(f"      ME范围：{archive_fitness[:, 1].min():.4f} ~ {archive_fitness[:, 1].max():.4f}")
    print(f"      ME含负值：{'是' if archive_fitness[:, 1].min() < 0 else '否'}")

    print("[7/7] Pareto决策（LINMAP + TOPSIS）")
    li_idx = linmap_decision(archive_fitness)
    to_idx = topsis_decision(archive_fitness)
    li_sol, li_fit = archive[li_idx], archive_fitness[li_idx]
    to_sol, to_fit = archive[to_idx], archive_fitness[to_idx]

    print(f"      LINMAP 推荐：PL={li_fit[0]:.2f}  ME={li_fit[1]:.4f}")
    print(f"      TOPSIS 推荐：PL={to_fit[0]:.2f}  ME={to_fit[1]:.4f}")

    print("      正在保存结果...")
    pareto_df = pd.DataFrame(archive, columns=feats)
    pareto_df["PL"] = archive_fitness[:, 0]
    pareto_df["ME"] = archive_fitness[:, 1]
    pareto_df.to_csv(output_path / "pareto_solutions.csv", index=False)

    rec_df = pd.DataFrame({
        "method": ["LINMAP", "TOPSIS"],
        "pitch": [li_sol[0], to_sol[0]],
        "yaw": [li_sol[1], to_sol[1]],
        "T": [li_sol[2], to_sol[2]],
        "Re": [li_sol[3], to_sol[3]],
        "PL": [li_fit[0], to_fit[0]],
        "ME": [li_fit[1], to_fit[1]]
    })
    rec_df.to_csv(output_path / "recommended_solutions.csv", index=False)
    np.save(output_path / "convergence_history.npy", np.array(convergence))

    config = {
        "n_particles": n_particles,
        "n_iterations": n_iterations,
        "actual_iterations": actual_iters,
        "early_stopped": actual_iters < n_iterations,
        "max_archive_size": max_archive_size,
        "boundary_method": boundary_method,
        "boundary_scale": boundary_scale if boundary_method == 'scale' else None,
        "boundary_percentiles": list(boundary_percentiles) if boundary_method == 'percentile' else None,
        "clean_outliers": clean_outliers,
        "ME_allow_negative": True,
        "ME_range": [float(archive_fitness[:, 1].min()), float(archive_fitness[:, 1].max())],
        "early_stop_patience": early_stop_patience,
        "early_stop_tol": early_stop_tol,
        "note": "ME为测量残差，允许负值，未做非负约束"
    }
    with open(output_path / "optimization_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("=" * 60)
    print("✅ MOPSO 优化完成！")
    print(f"📊 Pareto 解数量：{len(pareto_df)}")
    print(f"📉 PL 范围：{archive_fitness[:, 0].min():.2f} ~ {archive_fitness[:, 0].max():.2f}")
    print(f"📉 ME 范围：{archive_fitness[:, 1].min():.4f} ~ {archive_fitness[:, 1].max():.4f}")
    print("=" * 60)

    return {
        "pareto_solutions": pareto_df,
        "recommended": rec_df,
        "convergence_history": np.array(convergence),
        "config": config
    }


if __name__ == "__main__":
    # 示例运行（可根据需要调整参数）
    res = mopso_optimize(
        boundary_method='scale',    # 或 'percentile'
        boundary_scale=0.05,
        clean_outliers=False,
        early_stop_patience=30,
        early_stop_tol=1e-4
    )
    print(f"\n优化完成！Pareto解集：{len(res['pareto_solutions'])}个")