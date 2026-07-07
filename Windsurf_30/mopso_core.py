"""
mopso_core.py - MOPSO优化核心（独立版）
仅包含多目标粒子群优化算法，无文件 I/O 和决策后处理。
可灵活嵌入其他项目。
"""

import numpy as np
from typing import Optional, List, Tuple, Callable


class MOPSO:
    """
    多目标粒子群优化（MOPSO）核心实现。

    特性：
    - 自适应惯性权重（线性递减）
    - 自适应变异率（线性递减 + 步长下限）
    - 基于拥挤度距离的档案修剪与领导者选择
    - 早停机制（基于档案平均适应度改进量）
    """

    def __init__(self,
                 n_particles: int,
                 n_iterations: int,
                 n_variables: int,
                 n_objectives: int,
                 bounds: np.ndarray,
                 c1: float = 1.5,
                 c2: float = 1.5,
                 w_start: float = 0.9,
                 w_end: float = 0.4,
                 mutation_rate_start: float = 0.2,
                 mutation_rate_end: float = 0.05,
                 max_archive_size: Optional[int] = None,
                 early_stop_patience: int = 30,
                 early_stop_tol: float = 1e-4,
                 min_mutation_step: float = 0.001):
        """
        初始化MOPSO。

        Args:
            n_particles: 粒子数量
            n_iterations: 最大迭代次数
            n_variables: 决策变量维度
            n_objectives: 目标数量
            bounds: 变量边界，形状 (n_variables, 2)，每行 [min, max]
            c1, c2: 认知和社会系数
            w_start, w_end: 惯性权重起止值
            mutation_rate_start, mutation_rate_end: 变异率起止值
            max_archive_size: 档案最大容量（None时自动设为 max(200, n_particles*10)）
            early_stop_patience: 早停耐心值（代）
            early_stop_tol: 早停容忍度
            min_mutation_step: 变异步长下限
        """
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.n_variables = n_variables
        self.n_objectives = n_objectives
        self.bounds = bounds
        self.c1 = c1
        self.c2 = c2
        self.w_start = w_start
        self.w_end = w_end
        self.mutation_rate_start = mutation_rate_start
        self.mutation_rate_end = mutation_rate_end
        self.max_archive_size = max_archive_size if max_archive_size is not None else max(200, n_particles * 10)
        self.early_stop_patience = early_stop_patience
        self.early_stop_tol = early_stop_tol
        self.min_mutation_step = min_mutation_step

        # 当前动态参数
        self.w = w_start
        self.mutation_rate = mutation_rate_start

        # 初始化粒子
        self.positions = np.random.uniform(bounds[:, 0], bounds[:, 1],
                                           (n_particles, n_variables))
        self.velocities = np.zeros((n_particles, n_variables))

        # 个体最优
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = np.full((n_particles, n_objectives), np.inf)

        # 档案（Pareto解集）
        self.archive: List[np.ndarray] = []          # 位置
        self.archive_fitness: List[np.ndarray] = []  # 适应度
        self.convergence_history: List[np.ndarray] = []  # 每代档案平均适应度

        # 早停状态
        self.no_improve_count = 0
        self.actual_iterations = 0
        self.best_avg_fitness = np.full(n_objectives, np.inf)

    def dominates(self, f1: np.ndarray, f2: np.ndarray) -> bool:
        """f1是否支配f2（最小化问题）"""
        return np.all(f1 <= f2) and np.any(f1 < f2)

    def update_archive(self, positions: np.ndarray, fitness: np.ndarray):
        """更新Pareto档案"""
        for i in range(len(positions)):
            new_pos = positions[i]
            new_fit = fitness[i]

            # 检查是否被现有档案解支配
            dominated = False
            for af in self.archive_fitness:
                if self.dominates(af, new_fit):
                    dominated = True
                    break
            if dominated:
                continue

            # 移除被新解支配的旧解
            to_remove = []
            for idx, af in enumerate(self.archive_fitness):
                if self.dominates(new_fit, af):
                    to_remove.append(idx)
            for idx in reversed(to_remove):
                self.archive.pop(idx)
                self.archive_fitness.pop(idx)

            # 加入新解
            self.archive.append(new_pos.copy())
            self.archive_fitness.append(new_fit.copy())

        # 超限修剪
        if len(self.archive) > self.max_archive_size:
            self._prune_archive()

    def _prune_archive(self):
        """基于拥挤度距离修剪档案"""
        fitness = np.array(self.archive_fitness)
        n = len(fitness)
        distances = np.zeros(n)

        for obj in range(self.n_objectives):
            sorted_idx = np.argsort(fitness[:, obj])
            # 边界解给极大拥挤度
            distances[sorted_idx[0]] += 1e9
            distances[sorted_idx[-1]] += 1e9
            f_min = fitness[sorted_idx[0], obj]
            f_max = fitness[sorted_idx[-1], obj]
            f_range = f_max - f_min if f_max > f_min else 1.0
            for i in range(1, n - 1):
                distances[sorted_idx[i]] += (fitness[sorted_idx[i+1], obj] - fitness[sorted_idx[i-1], obj]) / f_range

        keep_idx = np.argsort(distances)[-self.max_archive_size:]
        self.archive = [self.archive[i] for i in keep_idx]
        self.archive_fitness = [self.archive_fitness[i] for i in keep_idx]

    def select_leader(self) -> Optional[np.ndarray]:
        """基于拥挤度轮盘赌选择领导者"""
        if len(self.archive) == 0:
            return None
        if len(self.archive) <= 5:
            idx = np.random.randint(0, len(self.archive))
            return self.archive[idx]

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
                distances[sorted_idx[i]] += (fitness[sorted_idx[i+1], obj] - fitness[sorted_idx[i-1], obj]) / f_range

        probs = distances / (np.sum(distances) + 1e-9)
        if np.all(probs == 0):
            probs = np.ones(n) / n
        idx = np.random.choice(np.arange(n), p=probs)
        return self.archive[idx]

    def mutate(self, position: np.ndarray, progress: float) -> np.ndarray:
        """自适应变异"""
        if np.random.random() < self.mutation_rate:
            sigma = 0.1 * (1 - progress) + 0.01
            mutation = np.random.normal(0, sigma, self.n_variables)
            scale = np.maximum(self.bounds[:, 1] - self.bounds[:, 0], self.min_mutation_step)
            position = position + mutation * scale
            position = np.clip(position, self.bounds[:, 0], self.bounds[:, 1])
        return position

    def optimize(self, objective_func: Callable[[np.ndarray], np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], int]:
        """
        执行优化。

        Args:
            objective_func: 批量目标函数，输入 (n_particles, n_variables)，输出 (n_particles, n_objectives)

        Returns:
            archive: Pareto解的位置列表
            archive_fitness: 对应的适应度列表
            convergence_history: 每代档案平均适应度列表
            actual_iterations: 实际迭代次数（早停可能减少）
        """
        for it in range(self.n_iterations):
            progress = it / (self.n_iterations - 1) if self.n_iterations > 1 else 0.0

            # 更新自适应参数
            self.w = self.w_start - (self.w_start - self.w_end) * progress
            self.mutation_rate = self.mutation_rate_start - (self.mutation_rate_start - self.mutation_rate_end) * progress

            # 评估适应度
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
                avg_fit = np.mean(self.archive_fitness, axis=0)
                self.convergence_history.append(avg_fit.copy())
            else:
                avg_fit = np.full(self.n_objectives, np.inf)

            # 早停检测
            improved = False
            if len(self.archive_fitness) > 0:
                for obj in range(self.n_objectives):
                    if avg_fit[obj] < self.best_avg_fitness[obj] - self.early_stop_tol:
                        improved = True
                        self.best_avg_fitness[obj] = avg_fit[obj]
            else:
                improved = True

            if not improved:
                self.no_improve_count += 1
                if self.no_improve_count >= self.early_stop_patience:
                    self.actual_iterations = it + 1
                    break
            else:
                self.no_improve_count = 0

            # 更新粒子的速度和位置
            for i in range(self.n_particles):
                leader = self.select_leader()
                if leader is None:
                    leader = self.pbest_positions[i]

                r1 = np.random.random(self.n_variables)
                r2 = np.random.random(self.n_variables)
                self.velocities[i] = (self.w * self.velocities[i] +
                                      self.c1 * r1 * (self.pbest_positions[i] - self.positions[i]) +
                                      self.c2 * r2 * (leader - self.positions[i]))
                self.positions[i] = self.positions[i] + self.velocities[i]
                self.positions[i] = np.clip(self.positions[i], self.bounds[:, 0], self.bounds[:, 1])

            # 变异
            for i in range(self.n_particles):
                self.positions[i] = self.mutate(self.positions[i], progress)

        else:
            self.actual_iterations = self.n_iterations

        return self.archive, self.archive_fitness, self.convergence_history, self.actual_iterations


# ========== 使用示例 ==========
if __name__ == "__main__":
    # 定义双目标测试函数（ZDT1 简化版，这里仅作示例）
    def test_objective(positions):
        n = len(positions)
        f1 = positions[:, 0]  # 第一个目标
        g = 1 + 9 * np.mean(positions[:, 1:], axis=1)
        f2 = g * (1 - np.sqrt(f1 / g))
        return np.column_stack([f1, f2])

    # 边界（决策变量 x1 ∈ [0,1], x2 ∈ [0,1]）
    bounds = np.array([[0.0, 1.0], [0.0, 1.0]])

    mopso = MOPSO(n_particles=50, n_iterations=100, n_variables=2, n_objectives=2, bounds=bounds)
    archive, archive_fitness, conv_hist, actual_iters = mopso.optimize(test_objective)

    print(f"实际迭代次数: {actual_iters}")
    print(f"Pareto解数量: {len(archive)}")
    print("第一个Pareto解的目标值:", archive_fitness[0])