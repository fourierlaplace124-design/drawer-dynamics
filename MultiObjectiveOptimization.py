import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import cumulative_trapezoid
import time
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import Dynamics as Dy

# 配置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class AdvancedMultiObjectiveOptimizer:
    """
    高级多目标抽屉优化器
    使用改进的目标函数和NSGA-II类似的算法
    """
    
    def __init__(self, drawer_system: Dy.DrawerDynamics2D, target_distance=0.3):
        self.drawer_system = drawer_system
        self.target_distance = target_distance
        self.baseline_computed = False
        self.time_baseline = None
        self.work_baseline = None
        
        print(f"初始化多目标优化器")
        print(f"目标拉出距离: {target_distance*100:.1f} cm")
        
    def compute_normalization_baselines(self):
        """计算归一化基准值"""
        print("正在计算归一化基准值...")
        
        # 计算理论最小时间（基于合理的最大加速度）
        max_reasonable_acceleration = 15.0  # m/s²
        self.time_baseline = np.sqrt(2 * self.target_distance / max_reasonable_acceleration)
        
        # 计算理论最小功（仅克服摩擦）
        friction_coefficient = self.drawer_system.params.friction_constant
        normal_force = self.drawer_system.params.mass * 9.81
        friction_force = friction_coefficient * normal_force
        self.work_baseline = friction_force * self.target_distance
        
        print(f"时间基准: {self.time_baseline:.3f} s")
        print(f"功耗基准: {self.work_baseline:.3f} J")
        
        self.baseline_computed = True
        
    def objective_function_raw(self, params):
        """
        原始目标函数：返回时间和功耗的原始值
        增强了数值稳定性和错误处理
        """
        b, c, deg = params
        
        # 参数边界检查和合理性验证
        if c <= 0:  # 只检查c，允许b为负数
            return float('inf'), float('inf')
        
        # 检查参数是否在合理范围内
        if b > 50 or c > 20 or abs(deg) > 45:
            return float('inf'), float('inf')
            
        # 临时修改applied_force函数
        def temp_applied_force(t, deg_override=None):
            actual_deg = deg if deg_override is None else deg_override
            deg_rad = np.radians(actual_deg)
            force_magnitude = b * t + c
            
            # 限制力的大小以避免数值不稳定
            force_magnitude = min(force_magnitude, 100.0)  # 最大100N
            
            return [force_magnitude * np.cos(deg_rad),
                   force_magnitude * np.sin(deg_rad)]
        
        original_force = self.drawer_system.applied_force
        self.drawer_system.applied_force = temp_applied_force
        
        try:
            # 运行仿真，使用更保守的参数
            initial_conditions = [0.0, 0.0, 0.0, 0.00, 0.0, 0.0]  # 给一个小的初始速度
            simulation_result = self.drawer_system.simulate(
                t_span=(0, 10),  # 减少仿真时间
                initial_conditions=initial_conditions,
                dt=0.005  # 减小时间步长提高稳定性
            )
            
            if simulation_result.success and hasattr(simulation_result, 'y'):
                # 检查结果是否包含无效值
                if np.any(np.isnan(simulation_result.y)) or np.any(np.isinf(simulation_result.y)):
                    return float('inf'), float('inf')
                
                # 提取结果
                x_history = simulation_result.y[0, :]
                time_points = simulation_result.t
                vx_history = simulation_result.y[3, :]
                vy_history = simulation_result.y[4, :]
                
                # 检查数据有效性
                if len(x_history) == 0 or len(time_points) == 0:
                    return float('inf'), float('inf')
                
                # 找到达到目标距离的时间
                target_indices = np.where(x_history >= self.target_distance)[0]
                
                if len(target_indices) > 0:
                    reach_idx = target_indices[0]
                    time_to_reach = time_points[reach_idx]
                    
                    # 检查时间是否合理
                    if time_to_reach <= 0 or time_to_reach > 10:
                        return float('inf'), float('inf')
                    
                    # 计算功耗（到达目标点为止）
                    time_slice = time_points[:reach_idx+1]
                    vx_slice = vx_history[:reach_idx+1]
                    vy_slice = vy_history[:reach_idx+1]
                    
                    # 检查速度数据有效性
                    if np.any(np.isnan(vx_slice)) or np.any(np.isnan(vy_slice)):
                        return float('inf'), float('inf')
                    
                    # 计算瞬时功率
                    power_history = []
                    for i, t in enumerate(time_slice):
                        try:
                            F = temp_applied_force(t)
                            if np.isnan(F[0]) or np.isnan(F[1]):
                                continue
                            power = F[0] * vx_slice[i] + F[1] * vy_slice[i]
                            if not np.isnan(power) and not np.isinf(power):
                                power_history.append(max(0, power))  # 只计算正功率
                        except:
                            continue
                    
                    # 计算总功
                    if len(power_history) > 1:
                        try:
                            total_work = cumulative_trapezoid(power_history, time_slice[:len(power_history)], initial=0)[-1]
                            if np.isnan(total_work) or np.isinf(total_work):
                                total_work = float('inf')
                        except:
                            total_work = float('inf')
                    else:
                        total_work = float('inf')
                        
                    # 最终检查结果合理性
                    if time_to_reach > 0 and total_work >= 0 and total_work < 1000:  # 合理的功耗上限
                        return time_to_reach, abs(total_work)
                    else:
                        return float('inf'), float('inf')
                else:
                    return float('inf'), float('inf')
            else:
                return float('inf'), float('inf')
                
        except Exception as e:
            # 静默处理错误，避免过多输出
            return float('inf'), float('inf')
        finally:
            self.drawer_system.applied_force = original_force
    
    def improved_objective_function(self, params):
        """
        改进的目标函数：基于效率的无量纲化目标
        """
        if not self.baseline_computed:
            self.compute_normalization_baselines()
            
        time_raw, work_raw = self.objective_function_raw(params)
        
        if time_raw == float('inf') or work_raw == float('inf'):
            return float('inf'), float('inf')
        
        # 效率损失计算（相对于理论最优值的超出程度）
        time_efficiency_loss = max(0, (time_raw - self.time_baseline) / self.time_baseline)
        energy_efficiency_loss = max(0, (work_raw - self.work_baseline) / self.work_baseline)
        
        return time_efficiency_loss, energy_efficiency_loss
    
    def pareto_optimization(self, param_ranges, population_size=40, generations=50, 
                          objective_type='improved'):
        """
        帕累托前沿优化
        
        Args:
            param_ranges: 参数范围字典
            population_size: 种群大小
            generations: 迭代代数
            objective_type: 目标函数类型 ('raw' 或 'improved')
        """
        print(f"\n开始帕累托优化...")
        print(f"种群大小: {population_size}, 迭代代数: {generations}")
        print(f"目标函数类型: {objective_type}")
        
        # 选择目标函数
        if objective_type == 'improved':
            obj_func = self.improved_objective_function
        else:
            obj_func = self.objective_function_raw
        
        # 初始化种群
        population = self.initialize_population(population_size, param_ranges)
        
        # 评估初始种群
        print("评估初始种群...")
        for individual in population:
            params = [individual['b'], individual['c'], individual['deg']]
            individual['objectives'] = obj_func(params)
        
        # 存储历史
        pareto_history = []
        
        # 进化循环
        for generation in range(generations):
            print(f"\n第 {generation+1}/{generations} 代...")
            
            # 非支配排序
            fronts = self.fast_non_dominated_sort(population)
            
            # 计算拥挤距离
            for front in fronts:
                self.calculate_crowding_distance(front)
            
            # 记录当前帕累托前沿
            if len(fronts[0]) > 0:
                pareto_history.append([ind.copy() for ind in fronts[0]])
                print(f"当前帕累托前沿解数量: {len(fronts[0])}")
            
            # 选择新种群
            new_population = []
            front_index = 0
            
            while len(new_population) < population_size and front_index < len(fronts):
                front = fronts[front_index]
                if len(new_population) + len(front) <= population_size:
                    new_population.extend(front)
                else:
                    # 按拥挤距离排序选择
                    remaining = population_size - len(new_population)
                    front.sort(key=lambda x: x.get('distance', 0), reverse=True)
                    new_population.extend(front[:remaining])
                front_index += 1
            
            # 生成子代
            if generation < generations - 1:  # 最后一代不需要生成子代
                offspring = self.generate_offspring(new_population, param_ranges)
                
                # 评估子代
                for individual in offspring:
                    params = [individual['b'], individual['c'], individual['deg']]
                    individual['objectives'] = obj_func(params)
                
                # 合并种群
                population = new_population + offspring
            else:
                population = new_population
        
        # 最终排序获得帕累托前沿
        final_fronts = self.fast_non_dominated_sort(population)
        final_pareto_front = final_fronts[0] if len(final_fronts) > 0 else []
        
        print(f"\n优化完成！最终帕累托前沿包含 {len(final_pareto_front)} 个解")
        
        return final_pareto_front, pareto_history
    
    def initialize_population(self, size, param_ranges):
        """初始化种群"""
        population = []
        for _ in range(size):
            individual = {
                'b': np.random.uniform(*param_ranges['b']),
                'c': np.random.uniform(*param_ranges['c']),
                'deg': np.random.uniform(*param_ranges['deg']),
                'objectives': None,
                'rank': None,
                'distance': 0
            }
            population.append(individual)
        return population
    
    def fast_non_dominated_sort(self, population):
        """快速非支配排序"""
        fronts = [[]]
        
        for individual in population:
            individual['domination_count'] = 0
            individual['dominated_solutions'] = []
            
            for other in population:
                if self.dominates(individual, other):
                    individual['dominated_solutions'].append(other)
                elif self.dominates(other, individual):
                    individual['domination_count'] += 1
            
            if individual['domination_count'] == 0:
                individual['rank'] = 0
                fronts[0].append(individual)
        
        i = 0
        while len(fronts[i]) > 0:
            next_front = []
            for individual in fronts[i]:
                for dominated in individual['dominated_solutions']:
                    dominated['domination_count'] -= 1
                    if dominated['domination_count'] == 0:
                        dominated['rank'] = i + 1
                        next_front.append(dominated)
            i += 1
            fronts.append(next_front)
        
        return fronts[:-1]  # 移除空的最后一层
    
    def dominates(self, individual1, individual2):
        """判断individual1是否支配individual2"""
        obj1 = individual1['objectives']
        obj2 = individual2['objectives']
        
        if obj1[0] == float('inf') or obj1[1] == float('inf'):
            return False
        if obj2[0] == float('inf') or obj2[1] == float('inf'):
            return True
            
        # 检查是否在所有目标上都不劣于individual2，且至少在一个目标上更优
        better_in_any = False
        for i in range(len(obj1)):
            if obj1[i] > obj2[i]:  # individual1在某个目标上更差
                return False
            elif obj1[i] < obj2[i]:  # individual1在某个目标上更好
                better_in_any = True
        
        return better_in_any
    
    def calculate_crowding_distance(self, front):
        """计算拥挤距离"""
        if len(front) <= 2:
            for individual in front:
                individual['distance'] = float('inf')
            return
        
        # 初始化距离
        for individual in front:
            individual['distance'] = 0
        
        # 对每个目标进行排序并计算距离
        for obj_index in range(len(front[0]['objectives'])):
            # 过滤掉无效解
            valid_front = [ind for ind in front if ind['objectives'][obj_index] != float('inf')]
            if len(valid_front) <= 2:
                continue
                
            valid_front.sort(key=lambda x: x['objectives'][obj_index])
            
            # 边界点设为无穷大
            valid_front[0]['distance'] = float('inf')
            valid_front[-1]['distance'] = float('inf')
            
            # 计算目标函数的范围
            obj_range = (valid_front[-1]['objectives'][obj_index] - 
                        valid_front[0]['objectives'][obj_index])
            
            if obj_range == 0:
                continue
            
            # 计算中间点的拥挤距离
            for i in range(1, len(valid_front) - 1):
                if valid_front[i]['distance'] != float('inf'):
                    distance = (valid_front[i + 1]['objectives'][obj_index] - 
                               valid_front[i - 1]['objectives'][obj_index]) / obj_range
                    valid_front[i]['distance'] += distance
    
    def generate_offspring(self, population, param_ranges):
        """生成子代"""
        offspring = []
        
        for _ in range(len(population)):
            # 锦标赛选择
            parent1 = self.tournament_selection(population)
            parent2 = self.tournament_selection(population)
            
            # 交叉操作
            child = self.crossover(parent1, parent2, param_ranges)
            
            # 变异操作
            self.mutation(child, param_ranges)
            
            offspring.append(child)
        
        return offspring
    
    def tournament_selection(self, population, tournament_size=3):
        """锦标赛选择"""
        tournament = np.random.choice(population, tournament_size, replace=False)
        
        # 选择排名最好的个体，如果排名相同则选择拥挤距离最大的
        best = min(tournament, key=lambda x: (x.get('rank', float('inf')), 
                                             -x.get('distance', 0)))
        return best
    
    def crossover(self, parent1, parent2, param_ranges):
        """SBX交叉操作"""
        child = {
            'objectives': None,
            'rank': None,
            'distance': 0
        }
        
        eta = 20  # 分布指数
        
        for param in ['b', 'c', 'deg']:
            if np.random.random() < 0.9:  # 交叉概率
                y1, y2 = parent1[param], parent2[param]
                
                if abs(y1 - y2) > 1e-14:
                    # SBX交叉
                    u = np.random.random()
                    if u <= 0.5:
                        beta = (2 * u) ** (1 / (eta + 1))
                    else:
                        beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))
                    
                    child[param] = 0.5 * ((1 + beta) * y1 + (1 - beta) * y2)
                else:
                    child[param] = y1
            else:
                child[param] = parent1[param]
            
            # 边界约束
            min_val, max_val = param_ranges[param]
            child[param] = np.clip(child[param], min_val, max_val)
        
        return child
    
    def mutation(self, individual, param_ranges):
        """多项式变异"""
        eta = 20  # 变异分布指数
        
        for param in ['b', 'c', 'deg']:
            if np.random.random() < 0.1:  # 变异概率
                y = individual[param]
                min_val, max_val = param_ranges[param]
                
                delta1 = (y - min_val) / (max_val - min_val)
                delta2 = (max_val - y) / (max_val - min_val)
                
                u = np.random.random()
                
                if u <= 0.5:
                    xy = 1 - delta1
                    val = (2 * u + (1 - 2 * u) * xy ** (eta + 1)) ** (1 / (eta + 1)) - 1
                else:
                    xy = 1 - delta2
                    val = 1 - (2 * (1 - u) + 2 * (u - 0.5) * xy ** (eta + 1)) ** (1 / (eta + 1))
                
                individual[param] = y + val * (max_val - min_val)
                individual[param] = np.clip(individual[param], min_val, max_val)
    
    def analyze_pareto_front(self, pareto_front):
        """分析帕累托前沿"""
        if not pareto_front:
            print("没有有效的帕累托前沿解")
            return
        
        print(f"\n=== 帕累托前沿分析 ===")
        print(f"解的数量: {len(pareto_front)}")
        
        # 提取目标函数值
        times = [ind['objectives'][0] for ind in pareto_front if ind['objectives'][0] != float('inf')]
        works = [ind['objectives'][1] for ind in pareto_front if ind['objectives'][1] != float('inf')]
        
        if not times or not works:
            print("所有解都无效")
            return
        
        print(f"时间目标范围: {min(times):.3f} ~ {max(times):.3f}")
        print(f"功耗目标范围: {min(works):.3f} ~ {max(works):.3f}")
        
        # 找到极端解
        time_best_idx = np.argmin(times)
        energy_best_idx = np.argmin(works)
        
        print(f"\n时间最优解:")
        time_best = pareto_front[time_best_idx]
        print(f"  参数: b={time_best['b']:.3f}, c={time_best['c']:.3f}, deg={time_best['deg']:.1f}°")
        print(f"  目标: 时间={time_best['objectives'][0]:.3f}, 功耗={time_best['objectives'][1]:.3f}")
        
        print(f"\n能效最优解:")
        energy_best = pareto_front[energy_best_idx]
        print(f"  参数: b={energy_best['b']:.3f}, c={energy_best['c']:.3f}, deg={energy_best['deg']:.1f}°")
        print(f"  目标: 时间={energy_best['objectives'][0]:.3f}, 功耗={energy_best['objectives'][1]:.3f}")
        
        # 平衡解（乘积最小）
        products = [times[i] * works[i] for i in range(len(times))]
        balance_idx = np.argmin(products)
        
        print(f"\n平衡解（时间×功耗最小）:")
        balance_best = pareto_front[balance_idx]
        print(f"  参数: b={balance_best['b']:.3f}, c={balance_best['c']:.3f}, deg={balance_best['deg']:.1f}°")
        print(f"  目标: 时间={balance_best['objectives'][0]:.3f}, 功耗={balance_best['objectives'][1]:.3f}")
        print(f"  乘积: {products[balance_idx]:.6f}")
        
        return {
            'time_best': time_best,
            'energy_best': energy_best,
            'balance_best': balance_best
        }
    
    def visualize_results(self, pareto_front, pareto_history=None):
        """可视化优化结果"""
        fig = plt.figure(figsize=(20, 12))
        
        # 1. 帕累托前沿图
        ax1 = plt.subplot(2, 3, 1)
        if pareto_front:
            times = [ind['objectives'][0] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            works = [ind['objectives'][1] for ind in pareto_front if ind['objectives'][1] != float('inf')]
            
            if times and works:
                ax1.scatter(times, works, c='red', s=60, alpha=0.8, edgecolors='black')
                ax1.set_xlabel('时间效率损失')
                ax1.set_ylabel('能效损失')
                ax1.set_title('帕累托前沿')
                ax1.grid(True, alpha=0.3)
        
        # 2. 参数分布图
        ax2 = plt.subplot(2, 3, 2)
        if pareto_front:
            bs = [ind['b'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            cs = [ind['c'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            degs = [ind['deg'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            
            if bs and cs:
                scatter = ax2.scatter(bs, cs, c=degs, s=60, alpha=0.8, cmap='viridis', edgecolors='black')
                ax2.set_xlabel('参数 b (时间系数)')
                ax2.set_ylabel('参数 c (常数项)')
                ax2.set_title('最优参数分布')
                ax2.grid(True, alpha=0.3)
                plt.colorbar(scatter, ax=ax2, label='角度 (度)')
        
        # 3. 收敛历史
        ax3 = plt.subplot(2, 3, 3)
        if pareto_history:
            generations = range(len(pareto_history))
            front_sizes = [len(front) for front in pareto_history]
            ax3.plot(generations, front_sizes, 'b-', linewidth=2, marker='o')
            ax3.set_xlabel('代数')
            ax3.set_ylabel('帕累托前沿解数量')
            ax3.set_title('收敛历史')
            ax3.grid(True, alpha=0.3)
        
        # 4. 3D参数空间
        ax4 = plt.subplot(2, 3, 4, projection='3d')
        if pareto_front:
            bs = [ind['b'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            cs = [ind['c'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            degs = [ind['deg'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            objectives = [ind['objectives'][0] + ind['objectives'][1] for ind in pareto_front 
                         if ind['objectives'][0] != float('inf')]
            
            if bs and cs and degs:
                scatter = ax4.scatter(bs, cs, degs, c=objectives, s=60, alpha=0.8, cmap='plasma')
                ax4.set_xlabel('参数 b')
                ax4.set_ylabel('参数 c')
                ax4.set_zlabel('角度 (度)')
                ax4.set_title('3D参数空间')
                plt.colorbar(scatter, ax=ax4, label='复合目标值')
        
        # 5. 目标函数关系
        ax5 = plt.subplot(2, 3, 5)
        if pareto_front:
            times = [ind['objectives'][0] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            works = [ind['objectives'][1] for ind in pareto_front if ind['objectives'][1] != float('inf')]
            
            if times and works:
                # 计算相关系数
                correlation = np.corrcoef(times, works)[0, 1]
                ax5.scatter(times, works, alpha=0.6)
                
                # 拟合趋势线
                z = np.polyfit(times, works, 1)
                p = np.poly1d(z)
                x_trend = np.linspace(min(times), max(times), 100)
                ax5.plot(x_trend, p(x_trend), "r--", alpha=0.8)
                
                ax5.set_xlabel('时间效率损失')
                ax5.set_ylabel('能效损失')
                ax5.set_title(f'目标函数关系 (r={correlation:.3f})')
                ax5.grid(True, alpha=0.3)
        
        # 6. 解的质量分布
        ax6 = plt.subplot(2, 3, 6)
        if pareto_front:
            objectives_sum = [ind['objectives'][0] + ind['objectives'][1] for ind in pareto_front 
                             if ind['objectives'][0] != float('inf')]
            
            if objectives_sum:
                ax6.hist(objectives_sum, bins=min(20, len(objectives_sum)), alpha=0.7, edgecolor='black')
                ax6.set_xlabel('复合目标值 (时间损失 + 能效损失)')
                ax6.set_ylabel('解的数量')
                ax6.set_title('解的质量分布')
                ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig

    def test_solution(self, solution, detailed=True):
        """
        测试单个解的性能
        
        Args:
            solution: 解的字典，包含参数和目标函数值
            detailed: 是否返回详细的仿真结果
        
        Returns:
            测试结果字典
        """
        print(f"\n=== 测试解的性能 ===")
        params = [solution['b'], solution['c'], solution['deg']]
        print(f"参数: b={solution['b']:.3f}, c={solution['c']:.3f}, deg={solution['deg']:.1f}°")
        
        # 临时修改applied_force函数
        def temp_applied_force(t, deg_override=None):
            actual_deg = solution['deg'] if deg_override is None else deg_override
            deg_rad = np.radians(actual_deg)
            force_magnitude = solution['b'] * t + solution['c']
            return [force_magnitude * np.cos(deg_rad), 
                   force_magnitude * np.sin(deg_rad)]
        
        original_force = self.drawer_system.applied_force
        self.drawer_system.applied_force = temp_applied_force
        
        try:
            # 运行详细仿真
            initial_conditions = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            simulation_result = self.drawer_system.simulate(
                t_span=(0, 15),
                initial_conditions=initial_conditions,
                dt=0.001  # 更高精度
            )
            
            if simulation_result.success:
                # 提取结果
                x_history = simulation_result.y[0, :]
                y_history = simulation_result.y[1, :]
                time_points = simulation_result.t
                vx_history = simulation_result.y[3, :]
                vy_history = simulation_result.y[4, :]
                
                # 找到达到目标距离的时间
                target_indices = np.where(x_history >= self.target_distance)[0]
                
                if len(target_indices) > 0:
                    reach_idx = target_indices[0]
                    time_to_reach = time_points[reach_idx]
                    
                    # 计算详细的性能指标
                    time_slice = time_points[:reach_idx+1]
                    x_slice = x_history[:reach_idx+1]
                    y_slice = y_history[:reach_idx+1]
                    vx_slice = vx_history[:reach_idx+1]
                    vy_slice = vy_history[:reach_idx+1]
                    
                    # 计算力和功率历史
                    force_history = []
                    power_history = []
                    for i, t in enumerate(time_slice):
                        F = temp_applied_force(t)
                        force_magnitude = np.sqrt(F[0]**2 + F[1]**2)
                        power = F[0] * vx_slice[i] + F[1] * vy_slice[i]
                        force_history.append(force_magnitude)
                        power_history.append(max(0, power))
                    
                    # 计算总功
                    if len(power_history) > 1:
                        total_work = cumulative_trapezoid(power_history, time_slice, initial=0)[-1]
                    else:
                        total_work = 0
                    
                    # 计算其他性能指标
                    max_velocity = np.sqrt(np.max(vx_slice**2 + vy_slice**2))
                    max_acceleration = np.max(np.abs(np.gradient(vx_slice, time_slice)))
                    max_force = np.max(force_history)
                    avg_power = np.mean(power_history)
                    max_power = np.max(power_history)
                    
                    # 计算轨迹平滑度（曲率变化）
                    if len(x_slice) > 3:
                        dx = np.gradient(x_slice, time_slice)
                        dy = np.gradient(y_slice, time_slice)
                        ddx = np.gradient(dx, time_slice)
                        ddy = np.gradient(dy, time_slice)
                        curvature = np.abs(dx * ddy - dy * ddx) / (dx**2 + dy**2)**(3/2)
                        curvature = curvature[~np.isnan(curvature)]
                        trajectory_smoothness = np.std(curvature) if len(curvature) > 0 else 0
                    else:
                        trajectory_smoothness = 0
                    
                    # 计算效率指标
                    if self.baseline_computed:
                        time_efficiency = self.time_baseline / time_to_reach
                        energy_efficiency = self.work_baseline / abs(total_work) if total_work > 0 else 0
                    else:
                        time_efficiency = 0
                        energy_efficiency = 0
                    
                    result = {
                        'success': True,
                        'time_to_reach': time_to_reach,
                        'total_work': abs(total_work),
                        'max_velocity': max_velocity,
                        'max_acceleration': max_acceleration,
                        'max_force': max_force,
                        'avg_power': avg_power,
                        'max_power': max_power,
                        'trajectory_smoothness': trajectory_smoothness,
                        'time_efficiency': time_efficiency,
                        'energy_efficiency': energy_efficiency,
                        'final_position': [x_slice[-1], y_slice[-1]]
                    }
                    
                    if detailed:
                        result.update({
                            'time_history': time_slice,
                            'position_history': [x_slice, y_slice],
                            'velocity_history': [vx_slice, vy_slice],
                            'force_history': force_history,
                            'power_history': power_history
                        })
                    
                    # 打印结果
                    print(f"到达时间: {time_to_reach:.3f} s")
                    print(f"总功耗: {abs(total_work):.3f} J")
                    print(f"最大速度: {max_velocity:.3f} m/s")
                    print(f"最大加速度: {max_acceleration:.3f} m/s²")
                    print(f"最大力: {max_force:.3f} N")
                    print(f"平均功率: {avg_power:.3f} W")
                    print(f"最大功率: {max_power:.3f} W")
                    print(f"轨迹平滑度: {trajectory_smoothness:.6f}")
                    if self.baseline_computed:
                        print(f"时间效率: {time_efficiency:.3f}")
                        print(f"能效: {energy_efficiency:.3f}")
                    print(f"最终位置: ({result['final_position'][0]:.3f}, {result['final_position'][1]:.3f})")
                    
                    return result
                else:
                    print("未能达到目标距离")
                    return {'success': False, 'reason': '未达到目标距离'}
            else:
                print("仿真失败")
                return {'success': False, 'reason': '仿真失败'}
                
        except Exception as e:
            print(f"测试错误: {e}")
            return {'success': False, 'reason': f'测试错误: {e}'}
        finally:
            self.drawer_system.applied_force = original_force
    
    def compare_solutions(self, solutions, labels=None):
        """
        比较多个解的性能
        
        Args:
            solutions: 解的列表
            labels: 解的标签列表
        
        Returns:
            比较结果字典
        """
        if not solutions:
            print("没有解可供比较")
            return None
        
        print(f"\n=== 解的性能比较 ===")
        
        if labels is None:
            labels = [f"解 {i+1}" for i in range(len(solutions))]
        
        results = []
        for i, solution in enumerate(solutions):
            print(f"\n--- {labels[i]} ---")
            result = self.test_solution(solution, detailed=False)
            if result['success']:
                result['label'] = labels[i]
                results.append(result)
        
        if not results:
            print("没有成功的解")
            return None
        
        # 创建比较表格
        print(f"\n=== 性能比较表 ===")
        print(f"{'解名称':<12} {'时间(s)':<8} {'功耗(J)':<8} {'最大速度':<8} {'最大力':<8} {'时间效率':<8} {'能效':<8}")
        print("-" * 80)
        
        for result in results:
            print(f"{result['label']:<12} {result['time_to_reach']:<8.3f} {result['total_work']:<8.3f} "
                  f"{result['max_velocity']:<8.3f} {result['max_force']:<8.3f} "
                  f"{result['time_efficiency']:<8.3f} {result['energy_efficiency']:<8.3f}")
        
        # 找到各项指标的最优解
        best_time = min(results, key=lambda x: x['time_to_reach'])
        best_energy = min(results, key=lambda x: x['total_work'])
        best_efficiency = max(results, key=lambda x: x['time_efficiency'] + x['energy_efficiency'])
        
        print(f"\n=== 最优解分析 ===")
        print(f"时间最优: {best_time['label']} ({best_time['time_to_reach']:.3f} s)")
        print(f"能效最优: {best_energy['label']} ({best_energy['total_work']:.3f} J)")
        print(f"综合最优: {best_efficiency['label']} (效率和: {best_efficiency['time_efficiency'] + best_efficiency['energy_efficiency']:.3f})")
        
        return {
            'results': results,
            'best_time': best_time,
            'best_energy': best_energy,
            'best_efficiency': best_efficiency
        }
    
    def save_results(self, pareto_front, pareto_history, filename=None):
        """
        保存优化结果到文件
        
        Args:
            pareto_front: 帕累托前沿
            pareto_history: 优化历史
            filename: 保存文件名
        """
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"pareto_results_{timestamp}.npz"
        
        try:
            # 准备保存数据
            save_data = {
                'pareto_front': pareto_front,
                'pareto_history': pareto_history,
                'target_distance': self.target_distance,
                'time_baseline': self.time_baseline,
                'work_baseline': self.work_baseline,
                'baseline_computed': self.baseline_computed
            }
            
            # 转换为numpy数组格式以便保存
            if pareto_front:
                front_params = np.array([[sol['b'], sol['c'], sol['deg']] for sol in pareto_front])
                front_objectives = np.array([sol['objectives'] for sol in pareto_front])
                save_data['front_params'] = front_params
                save_data['front_objectives'] = front_objectives
            
            np.savez_compressed(filename, **save_data)
            print(f"结果已保存到: {filename}")
            
        except Exception as e:
            print(f"保存失败: {e}")
    
    def load_results(self, filename):
        """
        从文件加载优化结果
        
        Args:
            filename: 文件名
        
        Returns:
            加载的结果字典
        """
        try:
            data = np.load(filename, allow_pickle=True)
            
            # 恢复基准值
            if 'baseline_computed' in data and data['baseline_computed']:
                self.baseline_computed = True
                self.time_baseline = float(data['time_baseline'])
                self.work_baseline = float(data['work_baseline'])
            
            # 重构帕累托前沿
            pareto_front = []
            if 'front_params' in data and 'front_objectives' in data:
                params = data['front_params']
                objectives = data['front_objectives']
                
                for i in range(len(params)):
                    solution = {
                        'b': float(params[i][0]),
                        'c': float(params[i][1]),
                        'deg': float(params[i][2]),
                        'objectives': tuple(objectives[i])
                    }
                    pareto_front.append(solution)
            
            pareto_history = data['pareto_history'].tolist() if 'pareto_history' in data else []
            
            print(f"成功加载结果: {filename}")
            print(f"帕累托前沿解数量: {len(pareto_front)}")
            
            return {
                'pareto_front': pareto_front,
                'pareto_history': pareto_history,
                'target_distance': float(data['target_distance']) if 'target_distance' in data else self.target_distance
            }
            
        except Exception as e:
            print(f"加载失败: {e}")
            return None
    
    def adaptive_optimization(self, param_ranges, max_generations=100,
                            convergence_threshold=1e-6, patience=10):
        """
        自适应优化：根据收敛情况动态调整参数
        
        Args:
            param_ranges: 参数范围
            max_generations: 最大代数
            convergence_threshold: 收敛阈值
            patience: 耐心值（多少代不改善后停止）
        """
        print(f"\n=== 开始自适应优化 ===")
        print(f"最大代数: {max_generations}")
        print(f"收敛阈值: {convergence_threshold}")
        print(f"耐心值: {patience}")
        
        # 初始参数
        population_size = 40
        current_generation = 0
        best_hypervolume = 0
        no_improvement_count = 0
        
        # 初始化种群
        population = self.initialize_population(population_size, param_ranges)
        
        # 评估初始种群
        obj_func = self.improved_objective_function
        for individual in population:
            params = [individual['b'], individual['c'], individual['deg']]
            individual['objectives'] = obj_func(params)
        
        pareto_history = []
        hypervolume_history = []
        
        while current_generation < max_generations:
            print(f"\n第 {current_generation+1}/{max_generations} 代...")
            
            # 非支配排序
            fronts = self.fast_non_dominated_sort(population)
            
            # 计算拥挤距离
            for front in fronts:
                self.calculate_crowding_distance(front)
            
            # 记录当前帕累托前沿
            if len(fronts[0]) > 0:
                current_front = [ind.copy() for ind in fronts[0]]
                pareto_history.append(current_front)
                
                # 计算超体积（简化版本）
                current_hypervolume = self.calculate_hypervolume(current_front)
                hypervolume_history.append(current_hypervolume)
                
                print(f"当前帕累托前沿解数量: {len(current_front)}")
                print(f"当前超体积: {current_hypervolume:.6f}")
                
                # 检查收敛
                if current_hypervolume > best_hypervolume + convergence_threshold:
                    best_hypervolume = current_hypervolume
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1
                
                if no_improvement_count >= patience:
                    print(f"连续 {patience} 代无改善，提前停止优化")
                    break
            
            # 动态调整种群大小
            if no_improvement_count > patience // 2:
                population_size = min(60, population_size + 5)  # 增加多样性
                print(f"增加种群大小到: {population_size}")
            
            # 选择新种群
            new_population = []
            front_index = 0
            
            while len(new_population) < population_size and front_index < len(fronts):
                front = fronts[front_index]
                if len(new_population) + len(front) <= population_size:
                    new_population.extend(front)
                else:
                    remaining = population_size - len(new_population)
                    front.sort(key=lambda x: x.get('distance', 0), reverse=True)
                    new_population.extend(front[:remaining])
                front_index += 1
            
            # 生成子代
            if current_generation < max_generations - 1:
                offspring = self.generate_offspring(new_population, param_ranges)
                
                # 评估子代
                for individual in offspring:
                    params = [individual['b'], individual['c'], individual['deg']]
                    individual['objectives'] = obj_func(params)
                
                population = new_population + offspring
            else:
                population = new_population
            
            current_generation += 1
        
        # 最终排序
        final_fronts = self.fast_non_dominated_sort(population)
        final_pareto_front = final_fronts[0] if len(final_fronts) > 0 else []
        
        print(f"\n自适应优化完成！")
        print(f"实际运行代数: {current_generation}")
        print(f"最终帕累托前沿包含 {len(final_pareto_front)} 个解")
        print(f"最终超体积: {hypervolume_history[-1] if hypervolume_history else 0:.6f}")
        
        return final_pareto_front, pareto_history, hypervolume_history
    
    def calculate_hypervolume(self, pareto_front, reference_point=None):
        """
        计算超体积指标（简化版本）
        
        Args:
            pareto_front: 帕累托前沿
            reference_point: 参考点
        
        Returns:
            超体积值
        """
        if not pareto_front:
            return 0.0
        
        # 提取有效的目标函数值
        objectives = []
        for ind in pareto_front:
            if ind['objectives'][0] != float('inf') and ind['objectives'][1] != float('inf'):
                objectives.append(ind['objectives'])
        
        if not objectives:
            return 0.0
        
        objectives = np.array(objectives)
        
        # 设置参考点（如果未提供）
        if reference_point is None:
            reference_point = np.max(objectives, axis=0) + 1.0
        
        # 简化的超体积计算（2D情况）
        if objectives.shape[1] == 2:
            # 按第一个目标排序
            sorted_indices = np.argsort(objectives[:, 0])
            sorted_objectives = objectives[sorted_indices]
            
            hypervolume = 0.0
            prev_y = reference_point[1]
            
            for i, (x, y) in enumerate(sorted_objectives):
                if i == 0:
                    hypervolume += (reference_point[0] - x) * (reference_point[1] - y)
                else:
                    hypervolume += (reference_point[0] - x) * (prev_y - y)
                prev_y = y
            
            return max(0.0, hypervolume)
        
        return 0.0
    
    def get_optimization_statistics(self, pareto_history):
        """
        获取优化过程的统计信息
        
        Args:
            pareto_history: 优化历史
        
        Returns:
            统计信息字典
        """
        if not pareto_history:
            return {}
        
        generations = len(pareto_history)
        front_sizes = [len(front) for front in pareto_history]
        
        # 计算收敛指标
        hypervolumes = []
        for front in pareto_history:
            hv = self.calculate_hypervolume(front)
            hypervolumes.append(hv)
        
        # 计算多样性指标
        diversity_metrics = []
        for front in pareto_history:
            if len(front) > 1:
                objectives = np.array([ind['objectives'] for ind in front
                                     if ind['objectives'][0] != float('inf')])
                if len(objectives) > 1:
                    # 计算目标空间的标准差作为多样性指标
                    diversity = np.mean(np.std(objectives, axis=0))
                    diversity_metrics.append(diversity)
                else:
                    diversity_metrics.append(0)
            else:
                diversity_metrics.append(0)
        
        stats = {
            'generations': generations,
            'front_sizes': front_sizes,
            'avg_front_size': np.mean(front_sizes),
            'max_front_size': np.max(front_sizes),
            'min_front_size': np.min(front_sizes),
            'hypervolumes': hypervolumes,
            'final_hypervolume': hypervolumes[-1] if hypervolumes else 0,
            'hypervolume_improvement': hypervolumes[-1] - hypervolumes[0] if len(hypervolumes) > 1 else 0,
            'diversity_metrics': diversity_metrics,
            'avg_diversity': np.mean(diversity_metrics) if diversity_metrics else 0
        }
        
        return stats
    
    def visualize_optimization_progress(self, pareto_history, stats=None):
        """
        可视化优化过程
        
        Args:
            pareto_history: 优化历史
            stats: 统计信息（可选）
        """
        if not pareto_history:
            print("没有优化历史可供可视化")
            return
        
        if stats is None:
            stats = self.get_optimization_statistics(pareto_history)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 帕累托前沿大小变化
        ax1 = axes[0, 0]
        generations = range(len(stats['front_sizes']))
        ax1.plot(generations, stats['front_sizes'], 'b-', linewidth=2, marker='o')
        ax1.set_xlabel('代数')
        ax1.set_ylabel('帕累托前沿解数量')
        ax1.set_title('前沿大小变化')
        ax1.grid(True, alpha=0.3)
        
        # 2. 超体积变化
        ax2 = axes[0, 1]
        if stats['hypervolumes']:
            ax2.plot(generations, stats['hypervolumes'], 'r-', linewidth=2, marker='s')
            ax2.set_xlabel('代数')
            ax2.set_ylabel('超体积')
            ax2.set_title('收敛性能')
            ax2.grid(True, alpha=0.3)
        
        # 3. 多样性变化
        ax3 = axes[1, 0]
        if stats['diversity_metrics']:
            ax3.plot(generations, stats['diversity_metrics'], 'g-', linewidth=2, marker='^')
            ax3.set_xlabel('代数')
            ax3.set_ylabel('多样性指标')
            ax3.set_title('种群多样性')
            ax3.grid(True, alpha=0.3)
        
        # 4. 最终帕累托前沿
        ax4 = axes[1, 1]
        final_front = pareto_history[-1]
        if final_front:
            times = [ind['objectives'][0] for ind in final_front if ind['objectives'][0] != float('inf')]
            works = [ind['objectives'][1] for ind in final_front if ind['objectives'][1] != float('inf')]
            
            if times and works:
                ax4.scatter(times, works, c='purple', s=60, alpha=0.8, edgecolors='black')
                ax4.set_xlabel('时间效率损失')
                ax4.set_ylabel('能效损失')
                ax4.set_title('最终帕累托前沿')
                ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 打印统计摘要
        print(f"\n=== 优化统计摘要 ===")
        print(f"总代数: {stats['generations']}")
        print(f"平均前沿大小: {stats['avg_front_size']:.1f}")
        print(f"最大前沿大小: {stats['max_front_size']}")
        print(f"最终超体积: {stats['final_hypervolume']:.6f}")
        print(f"超体积改善: {stats['hypervolume_improvement']:.6f}")
        print(f"平均多样性: {stats['avg_diversity']:.6f}")
        
        return fig


# 辅助函数和工具类
class OptimizationLogger:
    """优化过程日志记录器"""
    
    def __init__(self, log_file=None):
        self.log_file = log_file
        self.start_time = time.time()
        self.logs = []
        
    def log(self, message, level='INFO'):
        """记录日志"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        elapsed = time.time() - self.start_time
        log_entry = f"[{timestamp}] [{level}] [+{elapsed:.2f}s] {message}"
        
        print(log_entry)
        self.logs.append(log_entry)
        
        if self.log_file:
            try:
                with open(self.log_file, 'a', encoding='utf-8') as f:
                    f.write(log_entry + '\n')
            except Exception as e:
                print(f"日志写入失败: {e}")
    
    def save_logs(self, filename=None):
        """保存日志到文件"""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"optimization_log_{timestamp}.txt"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write('\n'.join(self.logs))
            print(f"日志已保存到: {filename}")
        except Exception as e:
            print(f"日志保存失败: {e}")


def create_parameter_ranges(b_range=(0.1, 10.0), c_range=(0.1, 5.0), deg_range=(-30, 30)):
    """
    创建标准参数范围
    
    Args:
        b_range: b参数范围
        c_range: c参数范围
        deg_range: 角度范围
    
    Returns:
        参数范围字典
    """
    return {
        'b': b_range,
        'c': c_range,
        'deg': deg_range
    }


def run_optimization_suite(drawer_system, target_distance=0.3,
                          param_ranges=None, save_results=True):
    """
    运行完整的优化套件
    
    Args:
        drawer_system: 抽屉动力学系统
        target_distance: 目标距离
        param_ranges: 参数范围
        save_results: 是否保存结果
    
    Returns:
        优化结果字典
    """
    print("=== 多目标优化套件 ===")
    
    # 创建优化器
    optimizer = AdvancedMultiObjectiveOptimizer(drawer_system, target_distance)
    
    # 设置默认参数范围
    if param_ranges is None:
        param_ranges = create_parameter_ranges()
    
    # 创建日志记录器
    logger = OptimizationLogger()
    logger.log("开始多目标优化")
    
    try:
        # 运行自适应优化
        logger.log("开始自适应优化")
        pareto_front, pareto_history, hypervolume_history = optimizer.adaptive_optimization(
            param_ranges, max_generations=100, convergence_threshold=1e-6, patience=10
        )
        
        # 分析结果
        logger.log("分析帕累托前沿")
        analysis_results = optimizer.analyze_pareto_front(pareto_front)
        
        # 获取统计信息
        logger.log("计算优化统计")
        stats = optimizer.get_optimization_statistics(pareto_history)
        
        # 可视化结果
        logger.log("生成可视化图表")
        optimizer.visualize_results(pareto_front, pareto_history)
        optimizer.visualize_optimization_progress(pareto_history, stats)
        
        # 测试最优解
        if analysis_results:
            logger.log("测试最优解性能")
            solutions = [analysis_results['time_best'],
                        analysis_results['energy_best'],
                        analysis_results['balance_best']]
            labels = ['时间最优', '能效最优', '平衡最优']
            comparison = optimizer.compare_solutions(solutions, labels)
        else:
            comparison = None
        
        # 保存结果
        if save_results:
            logger.log("保存优化结果")
            optimizer.save_results(pareto_front, pareto_history)
            logger.save_logs()
        
        logger.log("优化套件完成")
        
        return {
            'optimizer': optimizer,
            'pareto_front': pareto_front,
            'pareto_history': pareto_history,
            'hypervolume_history': hypervolume_history,
            'analysis_results': analysis_results,
            'stats': stats,
            'comparison': comparison,
            'logger': logger
        }
        
    except Exception as e:
        logger.log(f"优化过程出错: {e}", level='ERROR')
        raise e


if __name__ == "__main__":
    # 示例使用
    print("多目标优化模块已加载")
    print("使用 run_optimization_suite() 函数运行完整的优化流程")
