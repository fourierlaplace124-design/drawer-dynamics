"""
高斯过程力优化器 - 基于高斯过程的抽屉拉力策略优化

这个模块实现了一个完整的高斯过程优化系统，用于优化抽屉拉力策略。
主要功能包括：

1. 基于高斯过程的力函数建模
2. 多目标优化（能量消耗和完成时间）
3. 自适应控制点选择
4. 并行优化支持
5. 性能基准测试
6. 增强的可视化和结果保存

主要类：
- GaussianProcessForceOptimizer: 核心优化器类

主要函数：
- optimize_gp_force_strategy(): 基本GP优化
- multi_objective_gp_optimization(): 多目标优化
- parallel_gp_optimization(): 并行优化
- performance_benchmark(): 性能基准测试
- enhanced_visualization_suite(): 增强可视化

依赖库：
- numpy: 数值计算
- matplotlib: 可视化
- scikit-learn: 高斯过程回归
- scikit-optimize: 贝叶斯优化
- tqdm: 进度条显示
- concurrent.futures: 并行计算

"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
from skopt.acquisition import gaussian_ei
import warnings
import json
import pickle
import os
from datetime import datetime
import time
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
from numba import jit, njit

warnings.filterwarnings('ignore')

# 导入您的模块
import Dynamics as Dy

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== Numba优化的辅助函数 ====================

@njit
def calculate_friction_power_numba(corner_x, corner_y, x, y, vx, vy, omega,
                                  wall_positions, contact_stiffness, friction_constant):
    """计算单个角点的摩擦功率 - Numba优化版本"""
    friction_power = 0.0
    
    # 检查是否接触墙壁
    contact_left_wall = corner_y <= wall_positions[0]
    contact_right_wall = corner_y >= wall_positions[1]
    
    if contact_left_wall or contact_right_wall:
        # 计算穿透深度
        penetration_left = max(0.0, wall_positions[0] - corner_y) if corner_y <= wall_positions[0] else 0.0
        penetration_right = max(0.0, corner_y - wall_positions[1]) if corner_y >= wall_positions[1] else 0.0
        
        # 法向力
        N_left = contact_stiffness * penetration_left if penetration_left > 0 else 0.0
        N_right = contact_stiffness * penetration_right if penetration_right > 0 else 0.0
        normal_force = N_left + N_right
        
        # 计算该角的速度（考虑旋转）
        r_x = corner_x - x
        r_y = corner_y - y
        v_corner_x = vx - omega * r_y
        
        # 摩擦力大小
        friction_force = friction_constant * normal_force
        
        # 摩擦功率 = 摩擦力 × 速度（总是消耗能量）
        friction_power = friction_force * abs(v_corner_x)
    
    return friction_power

@njit
def calculate_energy_integrand_numba(fx, fy, vx, vy):
    """计算能量积分被积函数 - Numba优化版本"""
    power = fx * vx + fy * vy
    return abs(power)

@njit
def integrate_simpson_numba(y_values, dx):
    """辛普森积分法 - Numba优化版本"""
    n = len(y_values)
    if n < 3:
        return 0.0
    
    # 确保是奇数个点
    if n % 2 == 0:
        n = n - 1
    
    integral = y_values[0] + y_values[n-1]
    
    # 奇数索引项（乘以4）
    for i in range(1, n-1, 2):
        integral += 4 * y_values[i]
    
    # 偶数索引项（乘以2）
    for i in range(2, n-1, 2):
        integral += 2 * y_values[i]
    
    return integral * dx / 3.0

# ==================== 结束Numba优化函数 ====================

class GaussianProcessForceOptimizer:
    """基于高斯过程的自由形式拉力优化器"""
    
    def __init__(self, drawer_params, target_distance=0.30, simulation_time=2.0, 
                 n_control_points=8, kernel_type='rbf'):
        """
        初始化高斯过程力优化器
        
        Args:
            drawer_params: 抽屉参数
            target_distance: 目标距离
            simulation_time: 仿真时间
            n_control_points: 控制点数量（GP观测点）
            kernel_type: 核函数类型 'rbf', 'matern', 'composite'
        """
        self.drawer_params = drawer_params
        self.target_distance = target_distance
        self.simulation_time = simulation_time
        self.n_control_points = n_control_points
        self.kernel_type = kernel_type
        
        # 设置控制点时间位置
        self.control_times = np.linspace(0, simulation_time, n_control_points)
        
        # 创建GP模型
        self.gp_fx = self.create_gp_model()
        self.gp_fy = self.create_gp_model()
        
        # 创建抽屉系统
        self.drawer_system = self.create_gp_drawer_system()
        
        # 优化历史
        self.evaluation_count = 0
        self.best_fx_values = None
        self.best_fy_values = None
        self.optimization_history = []
        self.start_time = None
        
        # 创建结果保存目录
        self.results_dir = "gp_optimization_results"
        os.makedirs(self.results_dir, exist_ok=True)
        
    def create_gp_model(self):
        """创建高斯过程模型"""
        
        if self.kernel_type == 'rbf':
            # RBF核：适用于平滑函数
            kernel = RBF(length_scale=self.simulation_time/4, length_scale_bounds=(0.1, 2.0)) + \
                    WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0))
                    
        elif self.kernel_type == 'matern':
            # Matérn核：更灵活，适用于非平滑函数
            kernel = Matern(length_scale=self.simulation_time/4, nu=1.5, 
                          length_scale_bounds=(0.1, 2.0)) + \
                    WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0))
                    
        elif self.kernel_type == 'composite':
            # 复合核：结合不同频率成分
            kernel = (RBF(length_scale=self.simulation_time/2) + 
                     RBF(length_scale=self.simulation_time/8) + 
                     WhiteKernel(noise_level=0.1))
        
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,  # 数值稳定性
            normalize_y=True,
            n_restarts_optimizer=3
        )
        
        return gp
    
    def fit_gp_forces(self, fx_values, fy_values):
        """
        拟合GP力函数
        
        Args:
            fx_values: x方向力在控制点的值
            fy_values: y方向力在控制点的值
        """
        X = self.control_times.reshape(-1, 1)
        
        # 拟合x方向力的GP
        self.gp_fx.fit(X, fx_values)
        
        # 拟合y方向力的GP
        self.gp_fy.fit(X, fy_values)
    
    def predict_force_at_time(self, t):
        """
        在给定时间预测力值
        
        Args:
            t: 时间点或时间数组
            
        Returns:
            fx, fy: x和y方向的力
        """
        t_array = np.atleast_1d(t).reshape(-1, 1)
        
        fx_mean, fx_std = self.gp_fx.predict(t_array, return_std=True)
        fy_mean, fy_std = self.gp_fy.predict(t_array, return_std=True)
        
        if len(t_array) == 1:
            return fx_mean[0], fy_mean[0]
        else:
            return fx_mean, fy_mean
    
    def create_gp_drawer_system(self):
        """创建基于GP的抽屉系统"""
        
        class GPDrawerDynamics(Dy.DrawerDynamics2D):
            def __init__(self, params, optimizer_instance):
                super().__init__(params)
                self.optimizer = optimizer_instance
                
            def applied_force(self, t: float, deg: float = None) -> np.ndarray:
                """
                基于GP预测的力函数
                
                Args:
                    t: 时间
                    
                Returns:
                    np.ndarray: [Fx, Fy] x和y方向的力
                """
                # 确保时间在合理范围内
                t_clipped = np.clip(t, 0, self.optimizer.simulation_time)
                
                try:
                    fx, fy = self.optimizer.predict_force_at_time(t_clipped)
                    return np.array([float(fx), float(fy)])
                except:
                    # 如果GP还没有训练，返回零力
                    return np.array([0.0, 0.0])
        
        return GPDrawerDynamics(self.drawer_params, self)
    
    def simulate_with_control_values(self, control_values):
        """
        使用给定的控制点值运行仿真
        
        Args:
            control_values: 长度为2*n_control_points的数组，前n_control_points为fx值，后n_control_points为fy值
            
        Returns:
            simulation_result: 仿真结果
        """
        try:
            # 分离fx和fy值
            fx_values = control_values[:self.n_control_points]
            fy_values = control_values[self.n_control_points:]
            
            # 拟合GP模型
            self.fit_gp_forces(fx_values, fy_values)
            
            # 运行仿真
            initial_conditions = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            simulation_result = self.drawer_system.simulate(
                t_span=(0, self.simulation_time), 
                initial_conditions=initial_conditions,
                dt=0.01
            )
            
            return simulation_result
            
        except Exception as e:
            print(f"仿真失败: {e}")
            return None
    
    def calculate_energy_consumption(self, simulation_result, control_values):
        """计算能量消耗 - 使用Numba优化"""
        if simulation_result is None or not self.is_simulation_stable(simulation_result):
            return 1e6
            
        time_points = simulation_result.t
        state_history = simulation_result.y
        
        x_dot_history = state_history[3, :]
        y_dot_history = state_history[4, :]
        
        # 预计算所有时间点的力
        fx_values = np.zeros(len(time_points))
        fy_values = np.zeros(len(time_points))
        
        for i in range(len(time_points)):
            fx_values[i], fy_values[i] = self.predict_force_at_time(time_points[i])
        
        # 使用Numba优化的积分计算
        power_values = np.zeros(len(time_points))
        for i in range(len(time_points)):
            power_values[i] = calculate_energy_integrand_numba(
                fx_values[i], fy_values[i], x_dot_history[i], y_dot_history[i]
            )
        
        # 梯形积分
        total_energy = 0.0
        for i in range(1, len(time_points)):
            dt = time_points[i] - time_points[i-1]
            total_energy += (power_values[i] + power_values[i-1]) * dt / 2.0
        
        return total_energy
    
    def calculate_friction_waste_ratio(self, simulation_result, control_values):
        """
        计算摩擦浪费功与总功的比值 - 使用Numba优化
        
        Args:
            simulation_result: 仿真结果
            control_values: 控制点值
            
        Returns:
            friction_waste_ratio: 摩擦浪费功与总功的比值 (0-1之间，越小越好)
        """
        if simulation_result is None or not self.is_simulation_stable(simulation_result):
            return 1.0  # 最差情况
            
        time_points = simulation_result.t
        state_history = simulation_result.y
        
        x_dot_history = state_history[3, :]
        y_dot_history = state_history[4, :]
        theta_dot_history = state_history[5, :]
        
        x_history = state_history[0, :]
        y_history = state_history[1, :]
        theta_history = state_history[2, :]
        
        total_work_by_applied_force = 0.0  # 外力做的总功
        total_friction_work = 0.0  # 摩擦力做的总功（浪费的功）
        
        # 预计算所有时间点的力
        fx_values = np.zeros(len(time_points))
        fy_values = np.zeros(len(time_points))
        
        for i in range(len(time_points)):
            fx_values[i], fy_values[i] = self.predict_force_at_time(time_points[i])
        
        # 获取系统参数
        wall_positions = np.array(self.drawer_system.wall_positions)
        contact_stiffness = self.drawer_system.params.contact_stiffness
        friction_constant = self.drawer_system.params.friction_constant
        length = self.drawer_system.params.length
        width = self.drawer_system.params.width
        
        for i in range(len(time_points)):
            vx = x_dot_history[i]
            vy = y_dot_history[i]
            omega = theta_dot_history[i]
            
            x = x_history[i]
            y = y_history[i]
            theta = theta_history[i]
            
            # 外力做功功率
            power_applied = fx_values[i] * vx + fy_values[i] * vy
            
            # 使用Numba优化的动力学函数获取角点
            from Dynamics import get_drawer_corners_numba
            corners = get_drawer_corners_numba(x, y, theta, length, width)
            
            friction_power = 0.0
            
            # 计算每个角的摩擦功率
            for j in range(4):
                corner_x, corner_y = corners[j, 0], corners[j, 1]
                friction_power += calculate_friction_power_numba(
                    corner_x, corner_y, x, y, vx, vy, omega,
                    wall_positions, contact_stiffness, friction_constant
                )
            
            # 积分计算功
            if i > 0:
                dt = time_points[i] - time_points[i-1]
                total_work_by_applied_force += abs(power_applied) * dt
                total_friction_work += friction_power * dt
        
        # 计算摩擦浪费比值
        if total_work_by_applied_force > 0:
            friction_waste_ratio = total_friction_work / total_work_by_applied_force
            # 限制在合理范围内
            friction_waste_ratio = min(friction_waste_ratio, 1.0)
        else:
            friction_waste_ratio = 1.0  # 如果没有外力做功，认为全部浪费
        
        return friction_waste_ratio
    
    def calculate_completion_time(self, simulation_result):
        """计算完成时间"""
        if simulation_result is None or not self.is_simulation_stable(simulation_result):
            return 1e6
            
        time_points = simulation_result.t
        x_history = simulation_result.y[0, :]
        
        # 找到第一次达到目标距离的时间
        for i, x in enumerate(x_history):
            if x >= self.target_distance:
                return time_points[i]
        
        # 未达到目标的惩罚
        final_distance = x_history[-1]
        if final_distance < 0:
            return 1e6
        
        penalty_factor = max(0, 1 - final_distance / self.target_distance)
        return self.simulation_time + penalty_factor * self.simulation_time * 10
    
    def is_simulation_stable(self, simulation_result):
        """检查仿真稳定性"""
        if simulation_result is None or simulation_result.success == False:
            return False
            
        state_history = simulation_result.y
        
        # 检查NaN或无穷大
        if np.any(np.isnan(state_history)) or np.any(np.isinf(state_history)):
            return False
        
        # 检查位置合理性
        x_history = state_history[0, :]
        y_history = state_history[1, :]
        
        if np.max(np.abs(x_history)) > 3.0 or np.max(np.abs(y_history)) > 2.0:
            return False
        
        # 检查速度合理性
        velocity_history = np.sqrt(state_history[3, :]**2 + state_history[4, :]**2)
        if np.max(velocity_history) > 20.0:
            return False
        
        return True
    
    def calculate_force_smoothness_penalty(self, control_values):
        """
        计算力函数平滑度惩罚
        
        Args:
            control_values: 控制点值
            
        Returns:
            smoothness_penalty: 平滑度惩罚（二阶导数的平方积分近似）
        """
        fx_values = control_values[:self.n_control_points]
        fy_values = control_values[self.n_control_points:]
        
        # 计算二阶有限差分作为平滑度指标
        penalty_fx = 0.0
        penalty_fy = 0.0
        
        if len(fx_values) >= 3:
            for i in range(1, len(fx_values) - 1):
                d2fx = fx_values[i+1] - 2*fx_values[i] + fx_values[i-1]
                d2fy = fy_values[i+1] - 2*fy_values[i] + fy_values[i-1]
                penalty_fx += d2fx**2
                penalty_fy += d2fy**2
        
        return penalty_fx + penalty_fy
    
    def save_optimization_results(self, results, filename_prefix="gp_optimization"):
        """
        保存优化结果到文件
        
        Args:
            results: 优化结果字典
            filename_prefix: 文件名前缀
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 保存为JSON格式（可读性好）
            json_filename = os.path.join(self.results_dir, f"{filename_prefix}_{timestamp}.json")
            json_data = {
                'timestamp': timestamp,
                'drawer_params': {
                    'length': self.drawer_params.length,
                    'width': self.drawer_params.width,
                    'handle_width': self.drawer_params.handle_width,
                    'mass': self.drawer_params.mass,
                    'Izz': self.drawer_params.Izz,
                    'wall_gap': self.drawer_params.wall_gap
                },
                'optimization_settings': {
                    'target_distance': self.target_distance,
                    'simulation_time': self.simulation_time,
                    'n_control_points': self.n_control_points,
                    'kernel_type': self.kernel_type
                },
                'results': results,
                'optimization_history': self.optimization_history
            }
            
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            # 保存为pickle格式（完整对象）
            pickle_filename = os.path.join(self.results_dir, f"{filename_prefix}_{timestamp}.pkl")
            with open(pickle_filename, 'wb') as f:
                pickle.dump({
                    'optimizer': self,
                    'results': results
                }, f)
            
            logger.info(f"优化结果已保存到: {json_filename} 和 {pickle_filename}")
            return json_filename, pickle_filename
            
        except Exception as e:
            logger.error(f"保存优化结果失败: {e}")
            return None, None
    
    def load_optimization_results(self, filename):
        """
        从文件加载优化结果
        
        Args:
            filename: 结果文件路径
            
        Returns:
            loaded_data: 加载的数据
        """
        try:
            if filename.endswith('.json'):
                with open(filename, 'r', encoding='utf-8') as f:
                    return json.load(f)
            elif filename.endswith('.pkl'):
                with open(filename, 'rb') as f:
                    return pickle.load(f)
            else:
                raise ValueError("不支持的文件格式，请使用.json或.pkl文件")
                
        except Exception as e:
            logger.error(f"加载优化结果失败: {e}")
            return None
    
    def adaptive_control_points_selection(self, max_points=12, min_points=4):
        """
        自适应选择控制点数量
        
        Args:
            max_points: 最大控制点数量
            min_points: 最小控制点数量
            
        Returns:
            optimal_n_points: 最优控制点数量
        """
        logger.info("开始自适应控制点选择...")
        
        results = {}
        point_counts = range(min_points, max_points + 1, 2)
        
        for n_points in point_counts:
            logger.info(f"测试 {n_points} 个控制点...")
            
            # 创建临时优化器
            temp_optimizer = GaussianProcessForceOptimizer(
                self.drawer_params,
                target_distance=self.target_distance,
                simulation_time=self.simulation_time,
                n_control_points=n_points,
                kernel_type=self.kernel_type
            )
            
            # 快速优化测试
            optimization_space = []
            for i in range(n_points):
                optimization_space.append(Real(-20.0, 20.0, name=f'fx_{i}'))
            for i in range(n_points):
                optimization_space.append(Real(-10.0, 10.0, name=f'fy_{i}'))
            
            @use_named_args(optimization_space)
            def test_objective(**params):
                control_values = list(params.values())
                try:
                    simulation_result = temp_optimizer.simulate_with_control_values(control_values)
                    if not temp_optimizer.is_simulation_stable(simulation_result):
                        return 1e6
                    
                    energy = temp_optimizer.calculate_energy_consumption(simulation_result, control_values)
                    final_distance = simulation_result.y[0, -1]
                    
                    if final_distance < self.target_distance * 0.8:
                        return 1e6
                    
                    return energy
                except:
                    return 1e6
            
            # 快速优化（较少迭代次数）
            result = gp_minimize(
                func=test_objective,
                dimensions=optimization_space,
                n_calls=20,  # 较少的调用次数用于快速测试
                n_initial_points=8,
                random_state=42,
                verbose=False
            )
            
            results[n_points] = {
                'best_value': result.fun,
                'convergence_rate': np.mean(np.diff(result.func_vals[-5:])) if len(result.func_vals) > 5 else 0
            }
            
            logger.info(f"  {n_points} 控制点 - 最优值: {result.fun:.3f}")
        
        # 选择最优控制点数量（平衡性能和复杂度）
        scores = {}
        for n_points, data in results.items():
            # 综合评分：性能 + 收敛性 - 复杂度惩罚
            performance_score = 1.0 / (1.0 + data['best_value'])
            convergence_score = 1.0 / (1.0 + abs(data['convergence_rate']))
            complexity_penalty = n_points / max_points * 0.1
            
            scores[n_points] = performance_score + convergence_score - complexity_penalty
        
        optimal_n_points = max(scores.keys(), key=lambda k: scores[k])
        logger.info(f"自适应选择最优控制点数量: {optimal_n_points}")
        
        return optimal_n_points, results
    
    def enhanced_gp_model_with_hyperparameter_tuning(self):
        """
        增强的GP模型，包含超参数调优
        
        Returns:
            tuned_gp: 调优后的GP模型
        """
        if self.kernel_type == 'rbf':
            kernel = (ConstantKernel(1.0, (1e-3, 1e3)) *
                     RBF(length_scale=self.simulation_time/4, length_scale_bounds=(0.1, 2.0)) +
                     WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0)))
                     
        elif self.kernel_type == 'matern':
            kernel = (ConstantKernel(1.0, (1e-3, 1e3)) *
                     Matern(length_scale=self.simulation_time/4, nu=1.5,
                           length_scale_bounds=(0.1, 2.0)) +
                     WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0)))
                     
        elif self.kernel_type == 'composite':
            kernel = (ConstantKernel(1.0, (1e-3, 1e3)) *
                     (RBF(length_scale=self.simulation_time/2, length_scale_bounds=(0.5, 3.0)) +
                      RBF(length_scale=self.simulation_time/8, length_scale_bounds=(0.1, 1.0))) +
                     WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0)))
        
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5,  # 增加重启次数
            random_state=42
        )
        
        return gp
    
    def create_progress_callback(self, total_calls, objective_name="目标函数"):
        """
        创建优化进度回调函数
        
        Args:
            total_calls: 总调用次数
            objective_name: 目标函数名称
            
        Returns:
            callback: 进度回调函数
        """
        self.start_time = time.time()
        self.progress_bar = tqdm(total=total_calls, desc=f"优化{objective_name}")
        
        def callback(result):
            self.progress_bar.update(1)
            
            # 记录优化历史
            current_time = time.time()
            elapsed_time = current_time - self.start_time
            
            history_entry = {
                'iteration': len(self.optimization_history) + 1,
                'best_value': result.fun,
                'elapsed_time': elapsed_time,
                'current_x': result.x.tolist() if hasattr(result.x, 'tolist') else result.x
            }
            self.optimization_history.append(history_entry)
            
            # 更新进度条描述
            self.progress_bar.set_postfix({
                '最优值': f'{result.fun:.3f}',
                '时间': f'{elapsed_time:.1f}s'
            })
        
        return callback


def optimize_gp_force_strategy(drawer_params, target_distance=0.30, n_control_points=8,
                             n_calls=100, kernel_type='rbf', save_results=True,
                             adaptive_points=False):
    """
    使用高斯过程优化拉力策略
    
    Args:
        drawer_params: 抽屉参数
        target_distance: 目标距离
        n_control_points: 控制点数量
        n_calls: 优化调用次数
        kernel_type: 核函数类型
        save_results: 是否保存结果
        adaptive_points: 是否使用自适应控制点选择
    """
    
    # 自适应控制点选择
    if adaptive_points:
        temp_optimizer = GaussianProcessForceOptimizer(
            drawer_params,
            target_distance=target_distance,
            n_control_points=n_control_points,
            kernel_type=kernel_type
        )
        optimal_points, point_analysis = temp_optimizer.adaptive_control_points_selection()
        n_control_points = optimal_points
        logger.info(f"自适应选择控制点数量: {n_control_points}")
    
    # 创建优化器
    optimizer = GaussianProcessForceOptimizer(
        drawer_params,
        target_distance=target_distance,
        n_control_points=n_control_points,
        kernel_type=kernel_type
    )
    
    # 使用增强的GP模型
    optimizer.gp_fx = optimizer.enhanced_gp_model_with_hyperparameter_tuning()
    optimizer.gp_fy = optimizer.enhanced_gp_model_with_hyperparameter_tuning()
    
    # 定义优化空间：每个控制点的fx和fy值
    optimization_space = []
    
    # x方向力的控制点
    for i in range(n_control_points):
        optimization_space.append(Real(-25.0, 25.0, name=f'fx_{i}'))
    
    # y方向力的控制点
    for i in range(n_control_points):
        optimization_space.append(Real(-15.0, 15.0, name=f'fy_{i}'))
    
    print(f"高斯过程力优化 - 核函数: {kernel_type}")
    print(f"控制点数量: {n_control_points}, 优化空间维度: {len(optimization_space)}")
    
    # 能量优化目标函数
    @use_named_args(optimization_space)
    def energy_objective(**params):
        optimizer.evaluation_count += 1
        control_values = list(params.values())
        
        print(f"评估 #{optimizer.evaluation_count}")
        
        try:
            simulation_result = optimizer.simulate_with_control_values(control_values)
            
            if not optimizer.is_simulation_stable(simulation_result):
                return 1e6
            
            energy = optimizer.calculate_energy_consumption(simulation_result, control_values)
            
            # 距离约束惩罚
            final_distance = simulation_result.y[0, -1]
            if final_distance < target_distance * 0.85:
                distance_penalty = (target_distance - final_distance) * 2000
                energy += distance_penalty
            
            # 平滑度惩罚（可选）
            smoothness_penalty = optimizer.calculate_force_smoothness_penalty(control_values)
            energy += smoothness_penalty * 0.1  # 较小的权重
            
            print(f"  能量: {energy:.3f}, 最终距离: {final_distance:.3f}m")
            return energy
            
        except Exception as e:
            print(f"  仿真失败: {e}")
            return 1e6
    
    # 时间优化目标函数
    @use_named_args(optimization_space)
    def time_objective(**params):
        optimizer.evaluation_count += 1
        control_values = list(params.values())
        
        print(f"评估 #{optimizer.evaluation_count}")
        
        try:
            simulation_result = optimizer.simulate_with_control_values(control_values)
            
            if not optimizer.is_simulation_stable(simulation_result):
                return 1e6
            
            completion_time = optimizer.calculate_completion_time(simulation_result)
            
            print(f"  完成时间: {completion_time:.3f}s")
            return completion_time
            
        except Exception as e:
            print(f"  仿真失败: {e}")
            return 1e6
    
    # 摩擦浪费比值优化目标函数
    @use_named_args(optimization_space)
    def friction_waste_objective(**params):
        optimizer.evaluation_count += 1
        control_values = list(params.values())
        
        print(f"评估 #{optimizer.evaluation_count}")
        
        try:
            simulation_result = optimizer.simulate_with_control_values(control_values)
            
            if not optimizer.is_simulation_stable(simulation_result):
                return 1.0  # 最差的摩擦浪费比值
            
            friction_waste_ratio = optimizer.calculate_friction_waste_ratio(simulation_result, control_values)
            
            # 距离约束惩罚
            final_distance = simulation_result.y[0, -1]
            if final_distance < target_distance * 0.85:
                distance_penalty = (target_distance - final_distance) * 2.0
                friction_waste_ratio += distance_penalty
            
            print(f"  摩擦浪费比值: {friction_waste_ratio:.3f}, 最终距离: {final_distance:.3f}m")
            return friction_waste_ratio
            
        except Exception as e:
            print(f"  仿真失败: {e}")
            return 1.0
    
    print("\n" + "=" * 60)
    print("开始高斯过程力优化")
    print("=" * 60)
    
    # 1. 能量优化
    print("\n1. 优化能量消耗（最省力）...")
    optimizer.evaluation_count = 0
    energy_result = gp_minimize(
        func=energy_objective,
        dimensions=optimization_space,
        n_calls=n_calls,
        n_initial_points=max(15, n_control_points),
        acq_func='EI',
        random_state=42
    )
    
    # 保存最佳能量结果
    optimizer.best_fx_values = energy_result.x[:n_control_points]
    optimizer.best_fy_values = energy_result.x[n_control_points:]
    
    # 2. 时间优化
    print(f"\n2. 优化完成时间（最快）...")
    optimizer.evaluation_count = 0
    time_result = gp_minimize(
        func=time_objective,
        dimensions=optimization_space,
        n_calls=n_calls,
        n_initial_points=max(15, n_control_points),
        acq_func='EI',
        random_state=42
    )
    
    # 3. 摩擦浪费比值优化
    print(f"\n3. 优化摩擦浪费比值（最少浪费功）...")
    optimizer.evaluation_count = 0
    friction_waste_result = gp_minimize(
        func=friction_waste_objective,
        dimensions=optimization_space,
        n_calls=n_calls,
        n_initial_points=max(15, n_control_points),
        acq_func='EI',
        random_state=42
    )
    
    # 输出结果
    print("\n" + "=" * 60)
    print("高斯过程优化结果")
    print("=" * 60)
    print(f"\n🚀 最省力策略 - 最小能量: {energy_result.fun:.3f}")
    print(f"⚡ 最快策略 - 最短时间: {time_result.fun:.3f} 秒")
    print(f"🔧 最少浪费策略 - 最小摩擦浪费比值: {friction_waste_result.fun:.3f}")
    
    # 可视化结果
    visualize_gp_optimization_results(optimizer, energy_result, time_result, friction_waste_result)
    
    return energy_result, time_result, friction_waste_result, optimizer

def visualize_gp_optimization_results(optimizer, energy_result, time_result, friction_waste_result=None):
    """可视化高斯过程优化结果"""
    
    # 根据是否有摩擦浪费结果调整布局
    if friction_waste_result is not None:
        fig, axes = plt.subplots(4, 3, figsize=(18, 16))
        fig.suptitle('高斯过程力优化结果（包含摩擦浪费优化）', fontsize=16)
    else:
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        fig.suptitle('高斯过程力优化结果', fontsize=16)
    
    # 准备时间轴用于可视化
    t_fine = np.linspace(0, optimizer.simulation_time, 200)
    
    # 1. 最省力策略的力函数
    energy_fx_values = energy_result.x[:optimizer.n_control_points]
    energy_fy_values = energy_result.x[optimizer.n_control_points:]
    
    # 拟合GP并预测
    optimizer.fit_gp_forces(energy_fx_values, energy_fy_values)
    energy_fx_pred, energy_fy_pred = optimizer.predict_force_at_time(t_fine)
    
    axes[0, 0].plot(t_fine, energy_fx_pred, 'b-', label='Fx (GP)', linewidth=2)
    axes[0, 0].plot(t_fine, energy_fy_pred, 'r-', label='Fy (GP)', linewidth=2)
    axes[0, 0].scatter(optimizer.control_times, energy_fx_values, c='blue', s=50, zorder=5, label='Fx 控制点')
    axes[0, 0].scatter(optimizer.control_times, energy_fy_values, c='red', s=50, zorder=5, label='Fy 控制点')
    axes[0, 0].set_title('最省力策略 - GP力函数')
    axes[0, 0].set_xlabel('时间 (s)')
    axes[0, 0].set_ylabel('力 (N)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 最快策略的力函数
    time_fx_values = time_result.x[:optimizer.n_control_points]
    time_fy_values = time_result.x[optimizer.n_control_points:]
    
    optimizer.fit_gp_forces(time_fx_values, time_fy_values)
    time_fx_pred, time_fy_pred = optimizer.predict_force_at_time(t_fine)
    
    axes[0, 1].plot(t_fine, time_fx_pred, 'b-', label='Fx (GP)', linewidth=2)
    axes[0, 1].plot(t_fine, time_fy_pred, 'r-', label='Fy (GP)', linewidth=2)
    axes[0, 1].scatter(optimizer.control_times, time_fx_values, c='blue', s=50, zorder=5, label='Fx 控制点')
    axes[0, 1].scatter(optimizer.control_times, time_fy_values, c='red', s=50, zorder=5, label='Fy 控制点')
    axes[0, 1].set_title('最快策略 - GP力函数')
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('力 (N)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 摩擦浪费最少策略的力函数（如果存在）
    if friction_waste_result is not None:
        friction_fx_values = friction_waste_result.x[:optimizer.n_control_points]
        friction_fy_values = friction_waste_result.x[optimizer.n_control_points:]
        
        optimizer.fit_gp_forces(friction_fx_values, friction_fy_values)
        friction_fx_pred, friction_fy_pred = optimizer.predict_force_at_time(t_fine)
        
        axes[0, 2].plot(t_fine, friction_fx_pred, 'b-', label='Fx (GP)', linewidth=2)
        axes[0, 2].plot(t_fine, friction_fy_pred, 'r-', label='Fy (GP)', linewidth=2)
        axes[0, 2].scatter(optimizer.control_times, friction_fx_values, c='blue', s=50, zorder=5, label='Fx 控制点')
        axes[0, 2].scatter(optimizer.control_times, friction_fy_values, c='red', s=50, zorder=5, label='Fy 控制点')
        axes[0, 2].set_title('最少浪费策略 - GP力函数')
        axes[0, 2].set_xlabel('时间 (s)')
        axes[0, 2].set_ylabel('力 (N)')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 力的大小和方向
    energy_magnitude = np.sqrt(energy_fx_pred**2 + energy_fy_pred**2)
    time_magnitude = np.sqrt(time_fx_pred**2 + time_fy_pred**2)
    
    axes[1, 0].plot(t_fine, energy_magnitude, 'g-', linewidth=2, label='力大小')
    axes[1, 0].set_title('最省力策略 - 力的大小')
    axes[1, 0].set_xlabel('时间 (s)')
    axes[1, 0].set_ylabel('力大小 (N)')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(t_fine, time_magnitude, 'g-', linewidth=2, label='力大小')
    axes[1, 1].set_title('最快策略 - 力的大小')
    axes[1, 1].set_xlabel('时间 (s)')
    axes[1, 1].set_ylabel('力大小 (N)')
    axes[1, 1].grid(True, alpha=0.3)
    
    if friction_waste_result is not None:
        friction_magnitude = np.sqrt(friction_fx_pred**2 + friction_fy_pred**2)
        axes[1, 2].plot(t_fine, friction_magnitude, 'purple', linewidth=2, label='力大小')
        axes[1, 2].set_title('最少浪费策略 - 力的大小')
        axes[1, 2].set_xlabel('时间 (s)')
        axes[1, 2].set_ylabel('力大小 (N)')
        axes[1, 2].grid(True, alpha=0.3)
    
    # 5. 优化收敛过程
    axes[2, 0].plot(energy_result.func_vals, 'bo-', markersize=4)
    axes[2, 0].set_title('能量优化收敛过程')
    axes[2, 0].set_xlabel('迭代次数')
    axes[2, 0].set_ylabel('能量消耗')
    axes[2, 0].grid(True, alpha=0.3)
    
    axes[2, 1].plot(time_result.func_vals, 'ro-', markersize=4)
    axes[2, 1].set_title('时间优化收敛过程')
    axes[2, 1].set_xlabel('迭代次数')
    axes[2, 1].set_ylabel('完成时间 (s)')
    axes[2, 1].grid(True, alpha=0.3)
    
    if friction_waste_result is not None:
        axes[2, 2].plot(friction_waste_result.func_vals, 'mo-', markersize=4)
        axes[2, 2].set_title('摩擦浪费优化收敛过程')
        axes[2, 2].set_xlabel('迭代次数')
        axes[2, 2].set_ylabel('摩擦浪费比值')
        axes[2, 2].grid(True, alpha=0.3)
        
        # 6. 性能对比图
        # 运行三种策略的仿真
        energy_sim = optimizer.simulate_with_control_values(energy_result.x)
        time_sim = optimizer.simulate_with_control_values(time_result.x)
        friction_sim = optimizer.simulate_with_control_values(friction_waste_result.x)
        
        if energy_sim is not None and time_sim is not None and friction_sim is not None:
            # 计算各种性能指标
            energy_consumption_energy = optimizer.calculate_energy_consumption(energy_sim, energy_result.x)
            energy_consumption_time = optimizer.calculate_energy_consumption(time_sim, time_result.x)
            energy_consumption_friction = optimizer.calculate_energy_consumption(friction_sim, friction_waste_result.x)
            
            completion_time_energy = optimizer.calculate_completion_time(energy_sim)
            completion_time_time = optimizer.calculate_completion_time(time_sim)
            completion_time_friction = optimizer.calculate_completion_time(friction_sim)
            
            friction_waste_energy = optimizer.calculate_friction_waste_ratio(energy_sim, energy_result.x)
            friction_waste_time = optimizer.calculate_friction_waste_ratio(time_sim, time_result.x)
            friction_waste_friction = optimizer.calculate_friction_waste_ratio(friction_sim, friction_waste_result.x)
            
            # 性能对比柱状图
            strategies = ['最省力', '最快', '最少浪费']
            energies = [energy_consumption_energy, energy_consumption_time, energy_consumption_friction]
            times = [completion_time_energy, completion_time_time, completion_time_friction]
            waste_ratios = [friction_waste_energy, friction_waste_time, friction_waste_friction]
            
            axes[3, 0].bar(strategies, energies, color=['green', 'orange', 'purple'], alpha=0.7)
            axes[3, 0].set_title('能量消耗对比')
            axes[3, 0].set_ylabel('能量消耗')
            axes[3, 0].grid(True, alpha=0.3)
            
            axes[3, 1].bar(strategies, times, color=['green', 'orange', 'purple'], alpha=0.7)
            axes[3, 1].set_title('完成时间对比')
            axes[3, 1].set_ylabel('完成时间 (s)')
            axes[3, 1].grid(True, alpha=0.3)
            
            axes[3, 2].bar(strategies, waste_ratios, color=['green', 'orange', 'purple'], alpha=0.7)
            axes[3, 2].set_title('摩擦浪费比值对比')
            axes[3, 2].set_ylabel('摩擦浪费比值')
            axes[3, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def demonstrate_gp_strategies(optimizer, energy_result, time_result):
    """演示GP优化策略的仿真效果"""
    
    print("\n" + "=" * 60)
    print("演示高斯过程优化策略效果")
    print("=" * 60)
    
    # 仿真最省力策略
    print("\n仿真最省力GP策略...")
    energy_sim = optimizer.simulate_with_control_values(energy_result.x)
    
    # 仿真最快策略  
    print("仿真最快GP策略...")
    time_sim = optimizer.simulate_with_control_values(time_result.x)
    
    # 基准策略（恒定力）
    baseline_values = [5.0] * optimizer.n_control_points + [0.0] * optimizer.n_control_points
    print("仿真基准策略（恒定力）...")
    baseline_sim = optimizer.simulate_with_control_values(baseline_values)
    
    if energy_sim is None or time_sim is None or baseline_sim is None:
        print("部分仿真失败，无法进行完整比较")
        return
    
    # 绘制比较图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('GP优化策略仿真效果对比', fontsize=16)
    
    time_energy = energy_sim.t
    time_speed = time_sim.t
    time_baseline = baseline_sim.t
    
    # 位置对比
    axes[0, 0].plot(time_energy, energy_sim.y[0, :], 'g-', label='GP最省力', linewidth=2)
    axes[0, 0].plot(time_speed, time_sim.y[0, :], 'r-', label='GP最快', linewidth=2)
    axes[0, 0].plot(time_baseline, baseline_sim.y[0, :], 'b--', label='基准', linewidth=2)
    axes[0, 0].axhline(y=optimizer.target_distance, color='k', linestyle=':', label='目标距离')
    axes[0, 0].set_title('位移对比')
    axes[0, 0].set_xlabel('时间 (s)')
    axes[0, 0].set_ylabel('位移 (m)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # y位置对比
    axes[0, 1].plot(time_energy, energy_sim.y[1, :], 'g-', label='GP最省力')
    axes[0, 1].plot(time_speed, time_sim.y[1, :], 'r-', label='GP最快')
    axes[0, 1].plot(time_baseline, baseline_sim.y[1, :], 'b--', label='基准')
    axes[0, 1].set_title('侧向位移对比')
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('y位移 (m)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 速度对比
    v_energy = np.sqrt(energy_sim.y[3, :]**2 + energy_sim.y[4, :]**2)
    v_speed = np.sqrt(time_sim.y[3, :]**2 + time_sim.y[4, :]**2)
    v_baseline = np.sqrt(baseline_sim.y[3, :]**2 + baseline_sim.y[4, :]**2)
    
    axes[1, 0].plot(time_energy, v_energy, 'g-', label='GP最省力')
    axes[1, 0].plot(time_speed, v_speed, 'r-', label='GP最快')
    axes[1, 0].plot(time_baseline, v_baseline, 'b--', label='基准')
    axes[1, 0].set_title('速度大小对比')
    axes[1, 0].set_xlabel('时间 (s)')
    axes[1, 0].set_ylabel('速度 (m/s)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 角度对比
    axes[1, 1].plot(time_energy, np.rad2deg(energy_sim.y[2, :]), 'g-', label='GP最省力')
    axes[1, 1].plot(time_speed, np.rad2deg(time_sim.y[2, :]), 'r-', label='GP最快')
    axes[1, 1].plot(time_baseline, np.rad2deg(baseline_sim.y[2, :]), 'b--', label='基准')
    axes[1, 1].set_title('旋转角度对比')
    axes[1, 1].set_xlabel('时间 (s)')
    axes[1, 1].set_ylabel('角度 (度)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 计算性能指标
    energy_consumption_energy = optimizer.calculate_energy_consumption(energy_sim, energy_result.x)
    energy_consumption_speed = optimizer.calculate_energy_consumption(time_sim, time_result.x)
    energy_consumption_baseline = optimizer.calculate_energy_consumption(baseline_sim, baseline_values)
    
    completion_time_energy = optimizer.calculate_completion_time(energy_sim)
    completion_time_speed = optimizer.calculate_completion_time(time_sim)
    completion_time_baseline = optimizer.calculate_completion_time(baseline_sim)
    
    # 打印性能指标
    print("\nGP优化策略性能指标:")
    print(f"{'策略':<12} {'能量消耗':<12} {'完成时间':<12} {'最终位移':<12}")
    print("-" * 55)
    print(f"{'GP最省力':<12} {energy_consumption_energy:<12.3f} {completion_time_energy:<12.3f} {energy_sim.y[0, -1]:<12.3f}")
    print(f"{'GP最快':<12} {energy_consumption_speed:<12.3f} {completion_time_speed:<12.3f} {time_sim.y[0, -1]:<12.3f}")
    print(f"{'基准':<12} {energy_consumption_baseline:<12.3f} {completion_time_baseline:<12.3f} {baseline_sim.y[0, -1]:<12.3f}")
    
    return energy_sim, time_sim, baseline_sim

def visualize_gp_uncertainty(optimizer, control_values, n_samples=10):
    """
    可视化高斯过程的不确定性
    
    Args:
        optimizer: GP优化器
        control_values: 控制点值
        n_samples: 从GP采样的函数数量
    """
    
    # 拟合GP
    fx_values = control_values[:optimizer.n_control_points]
    fy_values = control_values[optimizer.n_control_points:]
    optimizer.fit_gp_forces(fx_values, fy_values)
    
    # 创建密集时间点用于可视化
    t_plot = np.linspace(0, optimizer.simulation_time, 200)
    X_plot = t_plot.reshape(-1, 1)
    
    # 预测均值和标准差
    fx_mean, fx_std = optimizer.gp_fx.predict(X_plot, return_std=True)
    fy_mean, fy_std = optimizer.gp_fy.predict(X_plot, return_std=True)
    
    # 从GP采样多个函数
    fx_samples = optimizer.gp_fx.sample_y(X_plot, n_samples)
    fy_samples = optimizer.gp_fy.sample_y(X_plot, n_samples)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('高斯过程不确定性可视化', fontsize=16)
    
    # Fx的不确定性
    axes[0, 0].plot(t_plot, fx_mean, 'b-', linewidth=2, label='均值')
    axes[0, 0].fill_between(t_plot, fx_mean - 2*fx_std, fx_mean + 2*fx_std, 
                           alpha=0.3, color='blue', label='95% 置信区间')
    for i in range(n_samples):
        axes[0, 0].plot(t_plot, fx_samples[:, i], 'b-', alpha=0.3, linewidth=1)
    axes[0, 0].scatter(optimizer.control_times, fx_values, c='red', s=50, zorder=5, label='观测点')
    axes[0, 0].set_title('Fx - 高斯过程不确定性')
    axes[0, 0].set_xlabel('时间 (s)')
    axes[0, 0].set_ylabel('Fx (N)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Fy的不确定性
    axes[0, 1].plot(t_plot, fy_mean, 'r-', linewidth=2, label='均值')
    axes[0, 1].fill_between(t_plot, fy_mean - 2*fy_std, fy_mean + 2*fy_std, 
                           alpha=0.3, color='red', label='95% 置信区间')
    for i in range(n_samples):
        axes[0, 1].plot(t_plot, fy_samples[:, i], 'r-', alpha=0.3, linewidth=1)
    axes[0, 1].scatter(optimizer.control_times, fy_values, c='blue', s=50, zorder=5, label='观测点')
    axes[0, 1].set_title('Fy - 高斯过程不确定性')
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('Fy (N)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 力的大小不确定性
    force_magnitude_samples = np.sqrt(fx_samples**2 + fy_samples**2)
    force_magnitude_mean = np.mean(force_magnitude_samples, axis=1)
    force_magnitude_std = np.std(force_magnitude_samples, axis=1)
    
    axes[1, 0].plot(t_plot, force_magnitude_mean, 'g-', linewidth=2, label='均值')
    axes[1, 0].fill_between(t_plot, force_magnitude_mean - 2*force_magnitude_std, 
                           force_magnitude_mean + 2*force_magnitude_std, 
                           alpha=0.3, color='green', label='95% 置信区间')
    for i in range(n_samples):
        axes[1, 0].plot(t_plot, force_magnitude_samples[:, i], 'g-', alpha=0.3, linewidth=1)
    axes[1, 0].set_title('力大小 - 不确定性')
    axes[1, 0].set_xlabel('时间 (s)')
    axes[1, 0].set_ylabel('力大小 (N)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # GP核函数超参数
    axes[1, 1].text(0.1, 0.8, f'GP核函数信息:', fontsize=12, fontweight='bold', transform=axes[1, 1].transAxes)
    axes[1, 1].text(0.1, 0.7, f'Fx 核函数: {optimizer.gp_fx.kernel_}', fontsize=10, transform=axes[1, 1].transAxes)
    axes[1, 1].text(0.1, 0.6, f'Fy 核函数: {optimizer.gp_fy.kernel_}', fontsize=10, transform=axes[1, 1].transAxes)
    axes[1, 1].text(0.1, 0.4, f'控制点数量: {optimizer.n_control_points}', fontsize=10, transform=axes[1, 1].transAxes)
    axes[1, 1].text(0.1, 0.3, f'仿真时间: {optimizer.simulation_time} s', fontsize=10, transform=axes[1, 1].transAxes)
    axes[1, 1].set_title('GP模型信息')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()

def compare_different_kernels(drawer_params, target_distance=0.30, n_calls=50):
    """
    比较不同核函数的优化效果
    
    Args:
        drawer_params: 抽屉参数
        target_distance: 目标距离
        n_calls: 每个核函数的优化调用次数
    """
    
    kernels = ['rbf', 'matern', 'composite']
    results = {}
    
    print("\n" + "=" * 60)
    print("比较不同GP核函数的优化效果")
    print("=" * 60)
    
    for kernel_type in kernels:
        print(f"\n正在测试 {kernel_type.upper()} 核函数...")
        
        try:
            energy_result, time_result, optimizer = optimize_gp_force_strategy(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_control_points=6,  # 较少的控制点以加快比较
                n_calls=n_calls,
                kernel_type=kernel_type
            )
            
            results[kernel_type] = {
                'energy_result': energy_result,
                'time_result': time_result,
                'optimizer': optimizer
            }
            
            print(f"{kernel_type.upper()} 核函数结果:")
            print(f"  最小能量: {energy_result.fun:.3f}")
            print(f"  最短时间: {time_result.fun:.3f} s")
            
        except Exception as e:
            print(f"{kernel_type.upper()} 核函数优化失败: {e}")
            continue
    
    # 可视化比较结果
    if results:
        visualize_kernel_comparison(results, target_distance)
    
    return results

def visualize_kernel_comparison(results, target_distance):
    """可视化不同核函数的比较结果"""
    
    n_kernels = len(results)
    fig, axes = plt.subplots(2, n_kernels, figsize=(5*n_kernels, 8))
    if n_kernels == 1:
        axes = axes.reshape(2, 1)
    fig.suptitle('不同GP核函数比较', fontsize=16)
    
    kernel_names = list(results.keys())
    
    # 为每个核函数绘制最优力函数
    for i, kernel_type in enumerate(kernel_names):
        result_data = results[kernel_type]
        optimizer = result_data['optimizer']
        energy_result = result_data['energy_result']
        
        # 设置最优参数
        fx_values = energy_result.x[:optimizer.n_control_points]
        fy_values = energy_result.x[optimizer.n_control_points:]
        optimizer.fit_gp_forces(fx_values, fy_values)
        
        # 预测力函数
        t_plot = np.linspace(0, optimizer.simulation_time, 200)
        fx_pred, fy_pred = optimizer.predict_force_at_time(t_plot)
        
        # 绘制力函数
        axes[0, i].plot(t_plot, fx_pred, 'b-', label='Fx', linewidth=2)
        axes[0, i].plot(t_plot, fy_pred, 'r-', label='Fy', linewidth=2)
        axes[0, i].scatter(optimizer.control_times, fx_values, c='blue', s=30)
        axes[0, i].scatter(optimizer.control_times, fy_values, c='red', s=30)
        axes[0, i].set_title(f'{kernel_type.upper()} 核函数\n能量: {energy_result.fun:.2f}')
        axes[0, i].set_xlabel('时间 (s)')
        axes[0, i].set_ylabel('力 (N)')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # 绘制收敛过程
        axes[1, i].plot(energy_result.func_vals, 'go-', markersize=3, label='能量优化')
        axes[1, i].set_title(f'{kernel_type.upper()} 收敛过程')
        axes[1, i].set_xlabel('迭代次数')
        axes[1, i].set_ylabel('目标函数值')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 打印性能总结
    print("\n核函数性能总结:")
    print(f"{'核函数':<12} {'最小能量':<12} {'最短时间':<12}")
    print("-" * 40)
    for kernel_type in kernel_names:
        result_data = results[kernel_type]
        energy_val = result_data['energy_result'].fun
        time_val = result_data['time_result'].fun
        print(f"{kernel_type.upper():<12} {energy_val:<12.3f} {time_val:<12.3f}")

def multi_objective_gp_optimization(drawer_params, target_distance=0.30, n_calls=100):
    """
    多目标GP优化：同时考虑能量和时间
    
    Args:
        drawer_params: 抽屉参数
        target_distance: 目标距离
        n_calls: 优化调用次数
    """
    
    optimizer = GaussianProcessForceOptimizer(
        drawer_params, 
        target_distance=target_distance, 
        n_control_points=8,
        kernel_type='matern'
    )
    
    # 定义优化空间
    optimization_space = []
    for i in range(optimizer.n_control_points):
        optimization_space.append(Real(-20.0, 20.0, name=f'fx_{i}'))
    for i in range(optimizer.n_control_points):
        optimization_space.append(Real(-10.0, 10.0, name=f'fy_{i}'))
    
    # 多目标函数：加权组合
    @use_named_args(optimization_space)
    def multi_objective(**params):
        control_values = list(params.values())
        
        try:
            simulation_result = optimizer.simulate_with_control_values(control_values)
            
            if not optimizer.is_simulation_stable(simulation_result):
                return 1e6
            
            # 计算两个目标
            energy = optimizer.calculate_energy_consumption(simulation_result, control_values)
            time = optimizer.calculate_completion_time(simulation_result)
            
            # 距离约束
            final_distance = simulation_result.y[0, -1]
            if final_distance < target_distance * 0.85:
                penalty = (target_distance - final_distance) * 5000
                return penalty
            
            # 归一化目标函数
            energy_norm = energy / 100.0  # 假设典型能量值在100左右
            time_norm = time / optimizer.simulation_time  # 归一化时间
            
            # 加权组合 (可调整权重)
            alpha = 0.5  # 能量权重
            beta = 0.5   # 时间权重
            
            combined_objective = alpha * energy_norm + beta * time_norm
            
            return combined_objective
            
        except Exception as e:
            return 1e6
    
    print("\n" + "=" * 60)
    print("多目标高斯过程优化")
    print("=" * 60)
    print("同时优化能量消耗和完成时间...")
    
    # 运行多目标优化
    multi_result = gp_minimize(
        func=multi_objective,
        dimensions=optimization_space,
        n_calls=n_calls,
        n_initial_points=15,
        acq_func='EI',
        random_state=42
    )
    
    print(f"多目标优化完成，最优值: {multi_result.fun:.4f}")
    
    # 分析最优解
    best_sim = optimizer.simulate_with_control_values(multi_result.x)
    if best_sim is not None:
        best_energy = optimizer.calculate_energy_consumption(best_sim, multi_result.x)
        best_time = optimizer.calculate_completion_time(best_sim)
        best_distance = best_sim.y[0, -1]
        
        print(f"最优解性能:")
        print(f"  能量消耗: {best_energy:.3f}")
        print(f"  完成时间: {best_time:.3f} s")
        print(f"  最终距离: {best_distance:.3f} m")
    
    # 可视化多目标结果
    visualize_multi_objective_result(optimizer, multi_result)
    
    return multi_result, optimizer

def visualize_multi_objective_result(optimizer, multi_result):
    """可视化多目标优化结果"""
    
    # 设置最优参数
    fx_values = multi_result.x[:optimizer.n_control_points]
    fy_values = multi_result.x[optimizer.n_control_points:]
    optimizer.fit_gp_forces(fx_values, fy_values)
    
    # 运行最优策略仿真
    best_sim = optimizer.simulate_with_control_values(multi_result.x)
    
    if best_sim is None:
        print("最优解仿真失败")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('多目标GP优化结果', fontsize=16)
    
    # 1. 最优力函数
    t_plot = np.linspace(0, optimizer.simulation_time, 200)
    fx_pred, fy_pred = optimizer.predict_force_at_time(t_plot)
    
    axes[0, 0].plot(t_plot, fx_pred, 'b-', label='Fx', linewidth=2)
    axes[0, 0].plot(t_plot, fy_pred, 'r-', label='Fy', linewidth=2)
    axes[0, 0].scatter(optimizer.control_times, fx_values, c='blue', s=50)
    axes[0, 0].scatter(optimizer.control_times, fy_values, c='red', s=50)
    axes[0, 0].set_title('多目标最优力函数')
    axes[0, 0].set_xlabel('时间 (s)')
    axes[0, 0].set_ylabel('力 (N)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 系统状态演化
    time_points = best_sim.t
    axes[0, 1].plot(time_points, best_sim.y[0, :], 'g-', label='x位移', linewidth=2)
    axes[0, 1].axhline(y=optimizer.target_distance, color='k', linestyle='--', label='目标距离')
    axes[0, 1].set_title('位移历程')
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('x位移 (m)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 速度和角速度
    velocity = np.sqrt(best_sim.y[3, :]**2 + best_sim.y[4, :]**2)
    axes[0, 2].plot(time_points, velocity, 'purple', label='速度大小', linewidth=2)
    axes[0, 2].plot(time_points, np.abs(best_sim.y[5, :]), 'orange', label='角速度', linewidth=2)
    axes[0, 2].set_title('速度历程')
    axes[0, 2].set_xlabel('时间 (s)')
    axes[0, 2].set_ylabel('速度 (m/s, rad/s)')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 优化收敛过程
    axes[1, 0].plot(multi_result.func_vals, 'bo-', markersize=4)
    axes[1, 0].set_title('多目标优化收敛')
    axes[1, 0].set_xlabel('迭代次数')
    axes[1, 0].set_ylabel('组合目标函数值')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 力的相位图
    axes[1, 1].plot(fx_pred, fy_pred, 'purple', linewidth=2)
    axes[1, 1].scatter(fx_values, fy_values, c='red', s=50, zorder=5)
    axes[1, 1].set_title('力的相位图')
    axes[1, 1].set_xlabel('Fx (N)')
    axes[1, 1].set_ylabel('Fy (N)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 系统轨迹
    axes[1, 2].plot(best_sim.y[0, :], best_sim.y[1, :], 'green', linewidth=2)
    axes[1, 2].scatter([0], [0], c='blue', s=100, marker='o', label='起点')
    axes[1, 2].scatter([best_sim.y[0, -1]], [best_sim.y[1, -1]], c='red', s=100, marker='*', label='终点')
    axes[1, 2].set_title('抽屉轨迹')
    axes[1, 2].set_xlabel('x位移 (m)')
    axes[1, 2].set_ylabel('y位移 (m)')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def performance_benchmark(drawer_params, target_distance=0.30, n_runs=5):
    """
    性能基准测试：比较不同配置的性能
    
    Args:
        drawer_params: 抽屉参数
        target_distance: 目标距离
        n_runs: 每个配置的运行次数
    """
    
    print("\n" + "=" * 60)
    print("性能基准测试")
    print("=" * 60)
    
    # 测试配置
    test_configs = [
        {'kernel': 'rbf', 'points': 6, 'calls': 50},
        {'kernel': 'matern', 'points': 6, 'calls': 50},
        {'kernel': 'composite', 'points': 6, 'calls': 50},
        {'kernel': 'matern', 'points': 8, 'calls': 50},
        {'kernel': 'matern', 'points': 10, 'calls': 50},
    ]
    
    benchmark_results = {}
    
    for config in test_configs:
        config_name = f"{config['kernel']}_{config['points']}pts"
        print(f"\n测试配置: {config_name}")
        
        results = []
        times = []
        
        for run in range(n_runs):
            print(f"  运行 {run+1}/{n_runs}...")
            
            start_time = time.time()
            try:
                energy_result, time_result, optimizer = optimize_gp_force_strategy(
                    drawer_params=drawer_params,
                    target_distance=target_distance,
                    n_control_points=config['points'],
                    n_calls=config['calls'],
                    kernel_type=config['kernel'],
                    save_results=False
                )
                
                run_time = time.time() - start_time
                
                results.append({
                    'energy': energy_result.fun,
                    'time': time_result.fun,
                    'run_time': run_time
                })
                times.append(run_time)
                
            except Exception as e:
                print(f"    运行失败: {e}")
                continue
        
        if results:
            # 计算统计信息
            energies = [r['energy'] for r in results]
            completion_times = [r['time'] for r in results]
            run_times = [r['run_time'] for r in results]
            
            benchmark_results[config_name] = {
                'config': config,
                'energy_mean': np.mean(energies),
                'energy_std': np.std(energies),
                'time_mean': np.mean(completion_times),
                'time_std': np.std(completion_times),
                'runtime_mean': np.mean(run_times),
                'runtime_std': np.std(run_times),
                'success_rate': len(results) / n_runs
            }
    
    # 打印基准测试结果
    print("\n" + "=" * 80)
    print("基准测试结果总结")
    print("=" * 80)
    print(f"{'配置':<15} {'能量均值':<10} {'时间均值':<10} {'运行时间':<10} {'成功率':<8}")
    print("-" * 80)
    
    for config_name, stats in benchmark_results.items():
        print(f"{config_name:<15} "
              f"{stats['energy_mean']:<10.2f} "
              f"{stats['time_mean']:<10.2f} "
              f"{stats['runtime_mean']:<10.1f}s "
              f"{stats['success_rate']:<8.1%}")
    
    # 可视化基准测试结果
    visualize_benchmark_results(benchmark_results)
    
    return benchmark_results

def visualize_benchmark_results(benchmark_results):
    """可视化基准测试结果"""
    
    if not benchmark_results:
        return
    
    configs = list(benchmark_results.keys())
    n_configs = len(configs)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('性能基准测试结果', fontsize=16)
    
    # 能量性能对比
    energy_means = [benchmark_results[c]['energy_mean'] for c in configs]
    energy_stds = [benchmark_results[c]['energy_std'] for c in configs]
    
    axes[0, 0].bar(range(n_configs), energy_means, yerr=energy_stds, capsize=5)
    axes[0, 0].set_title('能量消耗对比')
    axes[0, 0].set_xlabel('配置')
    axes[0, 0].set_ylabel('能量消耗')
    axes[0, 0].set_xticks(range(n_configs))
    axes[0, 0].set_xticklabels(configs, rotation=45)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 时间性能对比
    time_means = [benchmark_results[c]['time_mean'] for c in configs]
    time_stds = [benchmark_results[c]['time_std'] for c in configs]
    
    axes[0, 1].bar(range(n_configs), time_means, yerr=time_stds, capsize=5, color='orange')
    axes[0, 1].set_title('完成时间对比')
    axes[0, 1].set_xlabel('配置')
    axes[0, 1].set_ylabel('完成时间 (s)')
    axes[0, 1].set_xticks(range(n_configs))
    axes[0, 1].set_xticklabels(configs, rotation=45)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 运行时间对比
    runtime_means = [benchmark_results[c]['runtime_mean'] for c in configs]
    runtime_stds = [benchmark_results[c]['runtime_std'] for c in configs]
    
    axes[1, 0].bar(range(n_configs), runtime_means, yerr=runtime_stds, capsize=5, color='green')
    axes[1, 0].set_title('优化运行时间对比')
    axes[1, 0].set_xlabel('配置')
    axes[1, 0].set_ylabel('运行时间 (s)')
    axes[1, 0].set_xticks(range(n_configs))
    axes[1, 0].set_xticklabels(configs, rotation=45)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 成功率对比
    success_rates = [benchmark_results[c]['success_rate'] for c in configs]
    
    axes[1, 1].bar(range(n_configs), success_rates, color='red', alpha=0.7)
    axes[1, 1].set_title('优化成功率对比')
    axes[1, 1].set_xlabel('配置')
    axes[1, 1].set_ylabel('成功率')
    axes[1, 1].set_xticks(range(n_configs))
    axes[1, 1].set_xticklabels(configs, rotation=45)
    axes[1, 1].set_ylim(0, 1.1)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def parallel_gp_optimization(drawer_params, target_distance=0.30, n_control_points=8,
                           n_calls=100, kernel_type='matern', n_workers=4):
    """
    并行高斯过程优化
    
    Args:
        drawer_params: 抽屉参数
        target_distance: 目标距离
        n_control_points: 控制点数量
        n_calls: 优化调用次数
        kernel_type: 核函数类型
        n_workers: 并行工作进程数
    """
    
    print(f"\n并行GP优化 - 使用 {n_workers} 个工作进程")
    print("=" * 60)
    
    # 创建多个优化任务
    tasks = []
    for i in range(n_workers):
        task = {
            'task_id': i,
            'drawer_params': drawer_params,
            'target_distance': target_distance,
            'n_control_points': n_control_points,
            'n_calls': n_calls // n_workers,  # 分配调用次数
            'kernel_type': kernel_type,
            'random_seed': 42 + i  # 不同的随机种子
        }
        tasks.append(task)
    
    def run_single_optimization(task):
        """单个优化任务"""
        try:
            # 设置随机种子
            np.random.seed(task['random_seed'])
            
            optimizer = GaussianProcessForceOptimizer(
                task['drawer_params'],
                target_distance=task['target_distance'],
                n_control_points=task['n_control_points'],
                kernel_type=task['kernel_type']
            )
            
            # 定义优化空间
            optimization_space = []
            for i in range(task['n_control_points']):
                optimization_space.append(Real(-25.0, 25.0, name=f'fx_{i}'))
            for i in range(task['n_control_points']):
                optimization_space.append(Real(-15.0, 15.0, name=f'fy_{i}'))
            
            @use_named_args(optimization_space)
            def objective(**params):
                control_values = list(params.values())
                try:
                    simulation_result = optimizer.simulate_with_control_values(control_values)
                    if not optimizer.is_simulation_stable(simulation_result):
                        return 1e6
                    
                    energy = optimizer.calculate_energy_consumption(simulation_result, control_values)
                    final_distance = simulation_result.y[0, -1]
                    
                    if final_distance < task['target_distance'] * 0.85:
                        energy += (task['target_distance'] - final_distance) * 2000
                    
                    return energy
                except:
                    return 1e6
            
            # 运行优化
            result = gp_minimize(
                func=objective,
                dimensions=optimization_space,
                n_calls=task['n_calls'],
                n_initial_points=max(10, task['n_control_points']),
                acq_func='EI',
                random_state=task['random_seed'],
                verbose=False
            )
            
            return {
                'task_id': task['task_id'],
                'result': result,
                'optimizer': optimizer,
                'success': True
            }
            
        except Exception as e:
            return {
                'task_id': task['task_id'],
                'error': str(e),
                'success': False
            }
    
    # 并行执行优化任务
    start_time = time.time()
    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # 提交所有任务
        future_to_task = {executor.submit(run_single_optimization, task): task for task in tasks}
        
        # 收集结果
        results = []
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                result = future.result()
                results.append(result)
                if result['success']:
                    print(f"任务 {result['task_id']} 完成 - 最优值: {result['result'].fun:.3f}")
                else:
                    print(f"任务 {result['task_id']} 失败: {result['error']}")
            except Exception as e:
                print(f"任务 {task['task_id']} 异常: {e}")
    
    total_time = time.time() - start_time
    print(f"\n并行优化完成，总用时: {total_time:.1f} 秒")
    
    # 找到最佳结果
    successful_results = [r for r in results if r['success']]
    if successful_results:
        best_result = min(successful_results, key=lambda x: x['result'].fun)
        print(f"最佳结果来自任务 {best_result['task_id']}: {best_result['result'].fun:.3f}")
        
        return best_result, results
    else:
        print("所有并行任务都失败了")
        return None, results

def enhanced_visualization_suite(optimizer, energy_result, time_result):
    """增强的可视化套件"""
    
    print("\n生成增强可视化报告...")
    
    # 创建大型综合图表
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 力函数对比 (2x2)
    ax1 = fig.add_subplot(gs[0:2, 0:2])
    t_fine = np.linspace(0, optimizer.simulation_time, 300)
    
    # 最省力策略
    energy_fx = energy_result.x[:optimizer.n_control_points]
    energy_fy = energy_result.x[optimizer.n_control_points:]
    optimizer.fit_gp_forces(energy_fx, energy_fy)
    fx_energy, fy_energy = optimizer.predict_force_at_time(t_fine)
    
    # 最快策略
    time_fx = time_result.x[:optimizer.n_control_points]
    time_fy = time_result.x[optimizer.n_control_points:]
    optimizer.fit_gp_forces(time_fx, time_fy)
    fx_time, fy_time = optimizer.predict_force_at_time(t_fine)
    
    ax1.plot(t_fine, fx_energy, 'b-', linewidth=3, label='最省力 Fx', alpha=0.8)
    ax1.plot(t_fine, fy_energy, 'r-', linewidth=3, label='最省力 Fy', alpha=0.8)
    ax1.plot(t_fine, fx_time, 'b--', linewidth=2, label='最快 Fx', alpha=0.7)
    ax1.plot(t_fine, fy_time, 'r--', linewidth=2, label='最快 Fy', alpha=0.7)
    
    ax1.scatter(optimizer.control_times, energy_fx, c='blue', s=80, zorder=5, edgecolors='white')
    ax1.scatter(optimizer.control_times, energy_fy, c='red', s=80, zorder=5, edgecolors='white')
    
    ax1.set_title('优化力函数对比', fontsize=16, fontweight='bold')
    ax1.set_xlabel('时间 (s)', fontsize=12)
    ax1.set_ylabel('力 (N)', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. 力的大小和方向 (右上)
    ax2 = fig.add_subplot(gs[0, 2])
    energy_mag = np.sqrt(fx_energy**2 + fy_energy**2)
    time_mag = np.sqrt(fx_time**2 + fy_time**2)
    
    ax2.fill_between(t_fine, energy_mag, alpha=0.6, color='green', label='最省力')
    ax2.fill_between(t_fine, time_mag, alpha=0.6, color='orange', label='最快')
    ax2.set_title('力的大小', fontsize=14)
    ax2.set_xlabel('时间 (s)')
    ax2.set_ylabel('力大小 (N)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 力的相位图 (右上角)
    ax3 = fig.add_subplot(gs[0, 3])
    ax3.plot(fx_energy, fy_energy, 'g-', linewidth=3, label='最省力', alpha=0.8)
    ax3.plot(fx_time, fy_time, 'orange', linewidth=2, label='最快', alpha=0.7)
    ax3.scatter(energy_fx, energy_fy, c='green', s=60, zorder=5)
    ax3.scatter(time_fx, time_fy, c='orange', s=60, zorder=5)
    ax3.set_title('力的相位图', fontsize=14)
    ax3.set_xlabel('Fx (N)')
    ax3.set_ylabel('Fy (N)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.axis('equal')
    
    # 4. 收敛过程对比
    ax4 = fig.add_subplot(gs[1, 2:4])
    ax4.semilogy(energy_result.func_vals, 'g-', linewidth=2, label='能量优化', marker='o', markersize=4)
    ax4.semilogy(time_result.func_vals, 'orange', linewidth=2, label='时间优化', marker='s', markersize=4)
    ax4.set_title('优化收敛过程', fontsize=14)
    ax4.set_xlabel('迭代次数')
    ax4.set_ylabel('目标函数值 (对数尺度)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5-8. 仿真结果对比
    # 运行仿真
    energy_sim = optimizer.simulate_with_control_values(energy_result.x)
    time_sim = optimizer.simulate_with_control_values(time_result.x)
    
    if energy_sim is not None and time_sim is not None:
        # 位移对比
        ax5 = fig.add_subplot(gs[2, 0])
        ax5.plot(energy_sim.t, energy_sim.y[0, :], 'g-', linewidth=3, label='最省力')
        ax5.plot(time_sim.t, time_sim.y[0, :], 'orange', linewidth=2, label='最快')
        ax5.axhline(y=optimizer.target_distance, color='red', linestyle='--', alpha=0.7, label='目标')
        ax5.set_title('x位移对比')
        ax5.set_xlabel('时间 (s)')
        ax5.set_ylabel('位移 (m)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # y位移对比
        ax6 = fig.add_subplot(gs[2, 1])
        ax6.plot(energy_sim.t, energy_sim.y[1, :], 'g-', linewidth=3, label='最省力')
        ax6.plot(time_sim.t, time_sim.y[1, :], 'orange', linewidth=2, label='最快')
        ax6.set_title('y位移对比')
        ax6.set_xlabel('时间 (s)')
        ax6.set_ylabel('y位移 (m)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 速度对比
        ax7 = fig.add_subplot(gs[2, 2])
        v_energy = np.sqrt(energy_sim.y[3, :]**2 + energy_sim.y[4, :]**2)
        v_time = np.sqrt(time_sim.y[3, :]**2 + time_sim.y[4, :]**2)
        ax7.plot(energy_sim.t, v_energy, 'g-', linewidth=3, label='最省力')
        ax7.plot(time_sim.t, v_time, 'orange', linewidth=2, label='最快')
        ax7.set_title('速度大小对比')
        ax7.set_xlabel('时间 (s)')
        ax7.set_ylabel('速度 (m/s)')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 轨迹对比
        ax8 = fig.add_subplot(gs[2, 3])
        ax8.plot(energy_sim.y[0, :], energy_sim.y[1, :], 'g-', linewidth=3, label='最省力')
        ax8.plot(time_sim.y[0, :], time_sim.y[1, :], 'orange', linewidth=2, label='最快')
        ax8.scatter([0], [0], c='blue', s=100, marker='o', label='起点')
        ax8.set_title('抽屉轨迹对比')
        ax8.set_xlabel('x位移 (m)')
        ax8.set_ylabel('y位移 (m)')
        ax8.legend()
        ax8.grid(True, alpha=0.3)
        ax8.axis('equal')
    
    # 9. 性能指标总结
    ax9 = fig.add_subplot(gs[3, :])
    ax9.axis('off')
    
    # 计算性能指标
    if energy_sim is not None and time_sim is not None:
        energy_consumption_energy = optimizer.calculate_energy_consumption(energy_sim, energy_result.x)
        energy_consumption_time = optimizer.calculate_energy_consumption(time_sim, time_result.x)
        completion_time_energy = optimizer.calculate_completion_time(energy_sim)
        completion_time_time = optimizer.calculate_completion_time(time_sim)
        
        # 创建性能对比表格
        performance_text = f"""
        性能指标对比:
        
        策略          能量消耗      完成时间      最终位移      控制点数量
        ────────────────────────────────────────────────────────────
        最省力策略    {energy_consumption_energy:8.2f}    {completion_time_energy:8.2f}s   {energy_sim.y[0, -1]:8.3f}m   {optimizer.n_control_points}
        最快策略      {energy_consumption_time:8.2f}    {completion_time_time:8.2f}s   {time_sim.y[0, -1]:8.3f}m   {optimizer.n_control_points}
        
        优化设置:
        核函数类型: {optimizer.kernel_type}
        仿真时间: {optimizer.simulation_time}s
        目标距离: {optimizer.target_distance}m
        """
        
        ax9.text(0.1, 0.5, performance_text, fontsize=12, fontfamily='monospace',
                verticalalignment='center', transform=ax9.transAxes,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    plt.suptitle('高斯过程力优化 - 综合分析报告', fontsize=20, fontweight='bold', y=0.98)
    plt.show()
    
    # 保存图表
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"gp_optimization_report_{timestamp}.png"
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"可视化报告已保存为: {filename}")

if __name__ == "__main__":
    # 使用您的抽屉参数
    drawer_length = 0.40
    drawer_width = 0.30
    distance = 0.300000001
    m = 2
    J_1 = 0.04
    act_dis = 0.0
    Lambda = drawer_width/2 - act_dis
    Wall_gap = (distance - drawer_width) / 2
    
    drawer_params = Dy.DrawerParams(
        length=drawer_length,
        width=drawer_width,
        handle_width=Lambda,
        mass=m,
        Izz=J_1,
        wall_gap=Wall_gap
    )
    
    target_distance = 0.30
    
    # 选择运行哪种优化
    optimization_type = input("""
请选择优化类型:
1 - 基本GP优化 (能量和时间分别优化)
2 - 比较不同核函数
3 - 多目标GP优化
4 - 不确定性分析
5 - 性能基准测试
6 - 并行优化
7 - 自适应控制点优化
8 - 增强可视化报告
请输入选择 (1-8): """).strip()
    
    try:
        if optimization_type == "1":
            print("\n运行基本GP优化...")
            energy_result, time_result, optimizer = optimize_gp_force_strategy(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_control_points=8,
                n_calls=80,
                kernel_type='matern',
                save_results=True
            )
            
            # 演示效果
            demonstrate_gp_strategies(optimizer, energy_result, time_result)
            
            # 可视化不确定性
            print("\n可视化GP不确定性...")
            visualize_gp_uncertainty(optimizer, energy_result.x, n_samples=5)
            
            # 保存结果
            results_data = {
                'energy_result': {
                    'x': energy_result.x.tolist(),
                    'fun': energy_result.fun,
                    'func_vals': energy_result.func_vals.tolist()
                },
                'time_result': {
                    'x': time_result.x.tolist(),
                    'fun': time_result.fun,
                    'func_vals': time_result.func_vals.tolist()
                }
            }
            optimizer.save_optimization_results(results_data, "basic_gp_optimization")
            
        elif optimization_type == "2":
            print("\n比较不同核函数...")
            kernel_results = compare_different_kernels(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_calls=50
            )
            
        elif optimization_type == "3":
            print("\n运行多目标GP优化...")
            multi_result, multi_optimizer = multi_objective_gp_optimization(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_calls=100
            )
            
            # 保存多目标结果
            multi_results_data = {
                'multi_result': {
                    'x': multi_result.x.tolist(),
                    'fun': multi_result.fun,
                    'func_vals': multi_result.func_vals.tolist()
                }
            }
            multi_optimizer.save_optimization_results(multi_results_data, "multi_objective_gp")
            
        elif optimization_type == "4":
            print("\n运行不确定性分析...")
            # 先运行基本优化
            energy_result, time_result, optimizer = optimize_gp_force_strategy(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_control_points=6,
                n_calls=60,
                kernel_type='rbf'
            )
            
            # 详细的不确定性分析
            print("分析GP不确定性...")
            visualize_gp_uncertainty(optimizer, energy_result.x, n_samples=15)
            
        elif optimization_type == "5":
            print("\n运行性能基准测试...")
            benchmark_results = performance_benchmark(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_runs=3  # 减少运行次数以节省时间
            )
            
        elif optimization_type == "6":
            print("\n运行并行优化...")
            n_workers = min(4, os.cpu_count())  # 使用可用CPU核心数
            best_result, all_results = parallel_gp_optimization(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_control_points=8,
                n_calls=80,
                kernel_type='matern',
                n_workers=n_workers
            )
            
            if best_result:
                print(f"\n并行优化最佳结果: {best_result['result'].fun:.3f}")
                
        elif optimization_type == "7":
            print("\n运行自适应控制点优化...")
            energy_result, time_result, optimizer = optimize_gp_force_strategy(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_control_points=8,  # 初始值，会被自适应调整
                n_calls=80,
                kernel_type='matern',
                adaptive_points=True,
                save_results=True
            )
            
            print(f"自适应选择的控制点数量: {optimizer.n_control_points}")
            demonstrate_gp_strategies(optimizer, energy_result, time_result)
            
        elif optimization_type == "8":
            print("\n生成增强可视化报告...")
            # 先运行优化
            energy_result, time_result, optimizer = optimize_gp_force_strategy(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_control_points=8,
                n_calls=60,
                kernel_type='matern'
            )
            
            # 生成增强可视化
            enhanced_visualization_suite(optimizer, energy_result, time_result)
            
        else:
            print("无效选择，运行默认的基本GP优化...")
            energy_result, time_result, optimizer = optimize_gp_force_strategy(
                drawer_params=drawer_params,
                target_distance=target_distance,
                n_control_points=8,
                n_calls=80,
                kernel_type='matern',
                save_results=True
            )
            
            demonstrate_gp_strategies(optimizer, energy_result, time_result)
    
    except KeyboardInterrupt:
        print("\n用户中断了优化过程")
    except Exception as e:
        logger.error(f"优化过程中发生错误: {e}")
        print(f"错误: {e}")
        print("请检查输入参数和系统配置")
    finally:
        print("\n高斯过程力优化程序结束")

