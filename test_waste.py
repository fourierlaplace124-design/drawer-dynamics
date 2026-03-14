import Dynamics as Dy
from gaussian_process_force_optimizer import GaussianProcessForceOptimizer
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from numba import jit, njit

# ==================== 全局参数配置 ====================

# 抽屉物理参数
DRAWER_LENGTH = 0.40        # 抽屉长度 (m)
DRAWER_WIDTH = 0.30         # 抽屉宽度 (m)
HANDLE_WIDTH = 0.15         # 把手宽度 (m)
DRAWER_MASS = 2.0           # 抽屉质量 (kg)
DRAWER_IZZ = 0.04           # 转动惯量 (kg·m²)
WALL_GAP = 0.000001         # 墙壁间隙 (m)

# 优化参数 - 优化配置以获得更好结果
TARGET_DISTANCE = 0.30      # 目标距离 (m)
N_CONTROL_POINTS = 6        # 控制点数量 (增加到8个以获得更精细的控制)
N_CALLS = 80               # 优化调用次数 (增加迭代次数提高收敛质量)
SIMULATION_TIME = 1.0       # 仿真时间 (s) (增加仿真时间确保系统稳定)
KERNEL_TYPE = 'matern'      # 核函数类型 (Matern核对非平滑函数效果更好)

# 力的约束范围 - 优化力的范围以平衡性能和稳定性
FX_MIN = -15.0              # x方向力最小值 (N) (适度减小避免过大反向力)
FX_MAX = 25.0               # x方向力最大值 (N) (适度减小提高数值稳定性)
FY_MIN = -6.0               # y方向力最小值 (N) (减小侧向力范围)
FY_MAX = 10.0                # y方向力最大值 (N) (减小侧向力范围)

# 优化算法 - 改进算法参数
MAX_FORCE_THRESHOLD = 25.0  # 最大力阈值 (N) (与FX_MAX保持一致)
N_INITIAL_POINTS = 16       # 初始点数量 (增加初始探索点数)
ACQ_FUNC = 'EI'             # 采集函数 (Expected Improvement)
RANDOM_STATE = 42           # 随机种子 (使用经典种子值)

# 距离惩罚参数 - 优化惩罚机制
DISTANCE_PENALTY_FACTOR = 2.0    # 距离惩罚因子 (增加惩罚强度确保目标达成)
DISTANCE_TOLERANCE = 0.90        # 距离容忍度 (提高要求到85%以获得更精确结果)

# 可视化参数
PLOT_POINTS = 200           # 绘图点数
FIGURE_SIZE = (15, 8)       # 图形尺寸
COMPARISON_FIGURE_SIZE = (12, 8)  # 比较图形尺寸

# 策略比较参数 (修复：调整策略参数与力范围匹配)
CONSTANT_FORCE = 6.0        # 恒定力策略的力值 (修复：在合理范围内)
RAMP_FORCE_MIN = 3.0        # 递增力策略最小值 (修复：降低起始值)
RAMP_FORCE_MAX = 10.0       # 递增力策略最大值 (修复：在FX_MAX范围内)
PULSE_FORCES = [0.0, 12.0, 0.0, 12.0, 0.0, 8.0]  # 脉冲力策略 (修复：在力范围内)

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== Numba优化的辅助函数 ====================

@njit
def quick_force_check_numba(control_values, max_force_threshold):
    """快速检查力值是否超过阈值 - Numba优化版本"""
    for i in range(len(control_values)):
        if abs(control_values[i]) > max_force_threshold:
            return False
    return True

@njit
def calculate_force_variation_numba(force_values):
    """计算力的变化程度 - Numba优化版本"""
    if len(force_values) < 2:
        return 0.0
    
    variation = 0.0
    for i in range(1, len(force_values)):
        variation += abs(force_values[i] - force_values[i-1])
    
    return variation / (len(force_values) - 1)

@njit
def distance_penalty_numba(final_distance, target_distance, penalty_factor, tolerance):
    """计算距离惩罚 - Numba优化版本"""
    if final_distance < target_distance * tolerance:
        return (target_distance - final_distance) * penalty_factor
    return 0.0

# ==================== 结束Numba优化函数 ====================

def friction_waste_optimizer(drawer_params, target_distance=TARGET_DISTANCE,
                           n_control_points=N_CONTROL_POINTS, n_calls=N_CALLS,
                           kernel_type=KERNEL_TYPE, verbose=True):
    """
    摩擦功浪费优化器 - 专门优化摩擦功浪费比值
    
    Args:
        drawer_params: 抽屉参数
        target_distance: 目标距离
        n_control_points: 控制点数量
        n_calls: 优化调用次数
        kernel_type: 核函数类型
        verbose: 是否显示详细信息
    
    Returns:
        result: 优化结果
        optimizer: 优化器实例
    """
    
    print("=" * 60)
    print("摩擦功浪费优化器 - 最小化摩擦功浪费比值")
    print("=" * 60)
    print(f"目标: 最小化摩擦功浪费比值")
    print(f"控制点数量: {n_control_points}")
    print(f"核函数类型: {kernel_type}")
    print(f"优化迭代次数: {n_calls}")
    print("-" * 60)
    
    # 创建优化器（使用全局参数）
    optimizer = GaussianProcessForceOptimizer(
        drawer_params=drawer_params,
        target_distance=target_distance,
        simulation_time=SIMULATION_TIME,
        n_control_points=n_control_points,
        kernel_type=kernel_type
    )
    
    # 定义优化空间（使用全局参数）
    optimization_space = []
    
    # x方向力的控制点
    for i in range(n_control_points):
        optimization_space.append(Real(FX_MIN, FX_MAX, name=f'fx_{i}'))
    
    # y方向力的控制点
    for i in range(n_control_points):
        optimization_space.append(Real(FY_MIN, FY_MAX, name=f'fy_{i}'))
    
    print(f"优化空间维度: {len(optimization_space)}")
    
    # 创建进度条
    progress_bar = tqdm(total=n_calls, desc="摩擦浪费优化进度",
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
    
    # 存储优化历史
    optimization_history = []
    best_value = float('inf')
    start_time = time.time()
    
    # 摩擦功浪费目标函数（使用全局参数）
    @use_named_args(optimization_space)
    def friction_waste_objective(**params):
        control_values = list(params.values())
        
        # 更新进度条
        friction_waste_objective.call_count += 1
        current_time = time.time()
        elapsed_time = current_time - start_time
        eval_start_time = time.time()
        
        try:
            # 使用Numba优化的快速检查（使用全局参数）
            control_values_array = np.array(control_values)
            if not quick_force_check_numba(control_values_array, MAX_FORCE_THRESHOLD):
                result_value = 1.0  # 最差的摩擦浪费比值
                status = "力值过大"
            else:
                # 运行仿真
                simulation_result = optimizer.simulate_with_control_values(control_values)
                
                # 检查仿真稳定性
                if simulation_result is None or not optimizer.is_simulation_stable(simulation_result):
                    result_value = 1.0  # 最差的摩擦浪费比值
                    status = "不稳定"
                else:
                    # 计算摩擦功浪费比值
                    friction_waste_ratio = optimizer.calculate_friction_waste_ratio(simulation_result, control_values)
                    
                    # 检查是否达到目标距离
                    final_distance = simulation_result.y[0, -1]
                    
                    # 使用Numba优化的距离惩罚计算（使用全局参数）
                    distance_penalty = distance_penalty_numba(final_distance, target_distance,
                                                            DISTANCE_PENALTY_FACTOR, DISTANCE_TOLERANCE)
                    if distance_penalty > 0:
                        result_value = friction_waste_ratio + distance_penalty
                        status = f"距离不足({final_distance:.3f}m)"
                    else:
                        result_value = friction_waste_ratio
                        status = f"成功({final_distance:.3f}m)"
            
            # 记录历史
            optimization_history.append({
                'iteration': friction_waste_objective.call_count,
                'value': result_value,
                'elapsed_time': elapsed_time,
                'status': status
            })
            
            # 更新最佳值
            nonlocal best_value
            if result_value < best_value:
                best_value = result_value
            
            # 更新进度条（显示更多有用信息）
            progress_bar.update(1)
            eval_time = time.time() - eval_start_time
            progress_bar.set_postfix({
                '当前值': f'{result_value:.4f}',
                '最佳值': f'{best_value:.4f}',
                '评估时间': f'{eval_time:.2f}s',
                '状态': status[:8]  # 截断状态信息以节省空间
            })
            
            return result_value
            
        except Exception as e:
            # 记录失败
            optimization_history.append({
                'iteration': friction_waste_objective.call_count,
                'value': 1.0,
                'elapsed_time': elapsed_time,
                'status': f"失败: {str(e)[:20]}"
            })
            
            progress_bar.update(1)
            progress_bar.set_postfix({
                '当前值': '失败',
                '最佳值': f'{best_value:.4f}',
                '状态': '仿真失败'
            })
            
            return 1.0
    
    # 添加调用计数器
    friction_waste_objective.call_count = 0
    
    print("\n开始摩擦功浪费优化...")
    print("-" * 60)
    
    try:
        # 运行贝叶斯优化（使用全局参数）
        result = gp_minimize(
            func=friction_waste_objective,
            dimensions=optimization_space,
            n_calls=n_calls,
            n_initial_points=max(N_INITIAL_POINTS, n_control_points),
            acq_func=ACQ_FUNC,
            random_state=RANDOM_STATE,
            verbose=False
        )
    finally:
        # 确保进度条关闭
        progress_bar.close()
        
        total_time = time.time() - start_time
        
        print("\n摩擦功浪费优化完成!")
        print("=" * 60)
        print(f"最优摩擦浪费比值: {result.fun:.4f}")
        print(f"优化调用次数: {len(result.func_vals)}")
        print(f"总用时: {total_time:.1f} 秒")
        print(f"平均每次评估: {total_time/len(result.func_vals):.2f} 秒")
        
        # 显示优化统计
        successful_evals = [h for h in optimization_history if h['value'] < 0.9]
        failed_evals = len(optimization_history) - len(successful_evals)
        
        print(f"\n优化统计:")
        print(f"  成功评估: {len(successful_evals)}/{len(optimization_history)}")
        print(f"  失败评估: {failed_evals}")
        print(f"  成功率: {len(successful_evals)/len(optimization_history)*100:.1f}%")
        
        if successful_evals:
            values = [h['value'] for h in successful_evals]
            print(f"  最佳值: {min(values):.4f}")
            print(f"  平均值: {np.mean(values):.4f}")
            print(f"  标准差: {np.std(values):.4f}")
        
        # 验证最优解
        print("\n验证最优解...")
        best_sim = optimizer.simulate_with_control_values(result.x)
        if best_sim is not None:
            best_friction_waste = optimizer.calculate_friction_waste_ratio(best_sim, result.x)
            best_energy = optimizer.calculate_energy_consumption(best_sim, result.x)
            best_time = optimizer.calculate_completion_time(best_sim)
            best_distance = best_sim.y[0, -1]
            
            print(f"验证结果:")
            print(f"  摩擦浪费比值: {best_friction_waste:.4f}")
            print(f"  能量消耗: {best_energy:.3f}")
            print(f"  完成时间: {best_time:.3f} s")
            print(f"  最终距离: {best_distance:.3f} m")
            print(f"  目标达成: {'是' if best_distance >= target_distance * 0.9 else '否'}")
        
        # 将优化历史添加到结果中
        result.optimization_history = optimization_history
        
        return result, optimizer

def visualize_friction_waste_result(optimizer, result):
    """可视化摩擦功浪费优化结果"""
    
    # 设置最优参数
    fx_values = result.x[:optimizer.n_control_points]
    fy_values = result.x[optimizer.n_control_points:]
    optimizer.fit_gp_forces(fx_values, fy_values)
    
    # 运行最优策略仿真
    best_sim = optimizer.simulate_with_control_values(result.x)
    
    if best_sim is None:
        print("无法可视化：最优解仿真失败")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE)
    fig.suptitle('摩擦功浪费优化结果', fontsize=16, fontweight='bold')
    
    # 1. 最优力函数（使用全局参数）
    t_plot = np.linspace(0, optimizer.simulation_time, PLOT_POINTS)
    fx_pred, fy_pred = optimizer.predict_force_at_time(t_plot)
    
    axes[0, 0].plot(t_plot, fx_pred, 'b-', linewidth=2, label='Fx (GP预测)')
    axes[0, 0].plot(t_plot, fy_pred, 'r-', linewidth=2, label='Fy (GP预测)')
    axes[0, 0].scatter(optimizer.control_times, fx_values, c='blue', s=60, zorder=5, label='Fx 控制点')
    axes[0, 0].scatter(optimizer.control_times, fy_values, c='red', s=60, zorder=5, label='Fy 控制点')
    axes[0, 0].set_title('最优力函数（最少摩擦浪费）')
    axes[0, 0].set_xlabel('时间 (s)')
    axes[0, 0].set_ylabel('力 (N)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 力的大小
    force_magnitude = np.sqrt(fx_pred**2 + fy_pred**2)
    axes[0, 1].plot(t_plot, force_magnitude, 'g-', linewidth=2)
    axes[0, 1].fill_between(t_plot, force_magnitude, alpha=0.3, color='green')
    axes[0, 1].set_title('力的大小')
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('力大小 (N)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 优化收敛过程
    axes[0, 2].plot(result.func_vals, 'mo-', markersize=4)
    axes[0, 2].set_title('摩擦浪费优化收敛过程')
    axes[0, 2].set_xlabel('迭代次数')
    axes[0, 2].set_ylabel('摩擦浪费比值')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 位移历程
    time_points = best_sim.t
    axes[1, 0].plot(time_points, best_sim.y[0, :], 'g-', linewidth=2, label='x位移')
    axes[1, 0].axhline(y=optimizer.target_distance, color='r', linestyle='--', label='目标距离')
    axes[1, 0].set_title('位移历程')
    axes[1, 0].set_xlabel('时间 (s)')
    axes[1, 0].set_ylabel('位移 (m)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 速度历程
    velocity = np.sqrt(best_sim.y[3, :]**2 + best_sim.y[4, :]**2)
    axes[1, 1].plot(time_points, velocity, 'purple', linewidth=2)
    axes[1, 1].set_title('速度大小')
    axes[1, 1].set_xlabel('时间 (s)')
    axes[1, 1].set_ylabel('速度 (m/s)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 摩擦功浪费分析
    # 计算摩擦功浪费随时间的变化
    friction_power_history = []
    applied_power_history = []
    
    for i in range(len(time_points)):
        t = time_points[i]
        vx = best_sim.y[3, i]
        vy = best_sim.y[4, i]
        omega = best_sim.y[5, i]
        x = best_sim.y[0, i]
        y = best_sim.y[1, i]
        theta = best_sim.y[2, i]
        
        # 外力功率
        fx_applied, fy_applied = optimizer.predict_force_at_time(t)
        applied_power = fx_applied * vx + fy_applied * vy
        applied_power_history.append(abs(applied_power))
        
        # 摩擦功率（简化计算）
        corner_contacts = optimizer.drawer_system.check_wall_contact(x, y, theta)
        friction_power = 0.0
        
        if any(corner_contacts.values()):
            # 简化的摩擦功率估算
            friction_power = abs(applied_power) * 0.1  # 假设摩擦消耗约10%的功率
        
        friction_power_history.append(friction_power)
    
    axes[1, 2].plot(time_points, applied_power_history, 'b-', linewidth=2, label='外力功率')
    axes[1, 2].plot(time_points, friction_power_history, 'r-', linewidth=2, label='摩擦功率')
    axes[1, 2].set_title('功率分析')
    axes[1, 2].set_xlabel('时间 (s)')
    axes[1, 2].set_ylabel('功率 (W)')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def compare_friction_waste_strategies(optimizer, result, target_distance):
    """比较摩擦功浪费优化策略与其他策略"""
    
    print("\n" + "=" * 60)
    print("摩擦功浪费策略与其他策略比较")
    print("=" * 60)
    
    # 定义不同策略（使用全局参数）
    strategies = {
        "最少摩擦浪费": result.x,
        "恒定力": [CONSTANT_FORCE] * optimizer.n_control_points + [0.0] * optimizer.n_control_points,
        "递增力": list(np.linspace(RAMP_FORCE_MIN, RAMP_FORCE_MAX, optimizer.n_control_points)) + [0.0] * optimizer.n_control_points,
        "脉冲力": PULSE_FORCES[:optimizer.n_control_points] + [0.0] * optimizer.n_control_points
    }
    
    results = {}
    
    for strategy_name, control_values in strategies.items():
        print(f"\n运行策略: {strategy_name}")
        sim = optimizer.simulate_with_control_values(control_values)
        
        if sim is not None and optimizer.is_simulation_stable(sim):
            friction_waste = optimizer.calculate_friction_waste_ratio(sim, control_values)
            energy = optimizer.calculate_energy_consumption(sim, control_values)
            time = optimizer.calculate_completion_time(sim)
            distance = sim.y[0, -1]
            
            results[strategy_name] = {
                'friction_waste': friction_waste,
                'energy': energy,
                'time': time,
                'distance': distance
            }
            
            print(f"  摩擦浪费比值: {friction_waste:.4f}")
            print(f"  能量消耗: {energy:.3f}")
            print(f"  完成时间: {time:.3f}s")
            print(f"  最终距离: {distance:.3f}m")
        else:
            print(f"  策略 {strategy_name} 仿真失败")
    
    # 可视化比较结果（使用全局参数）
    if len(results) > 1:
        fig, axes = plt.subplots(2, 2, figsize=COMPARISON_FIGURE_SIZE)
        fig.suptitle('摩擦功浪费策略比较', fontsize=16)
        
        strategies_list = list(results.keys())
        friction_wastes = [results[s]['friction_waste'] for s in strategies_list]
        energies = [results[s]['energy'] for s in strategies_list]
        times = [results[s]['time'] for s in strategies_list]
        distances = [results[s]['distance'] for s in strategies_list]
        
        # 摩擦浪费比值对比
        bars1 = axes[0, 0].bar(strategies_list, friction_wastes, color='salmon', alpha=0.7)
        axes[0, 0].set_title('摩擦浪费比值对比')
        axes[0, 0].set_ylabel('摩擦浪费比值')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        for bar, waste in zip(bars1, friction_wastes):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(friction_wastes)*0.01,
                           f'{waste:.3f}', ha='center', va='bottom')
        
        # 能量消耗对比
        axes[0, 1].bar(strategies_list, energies, color='lightblue', alpha=0.7)
        axes[0, 1].set_title('能量消耗对比')
        axes[0, 1].set_ylabel('能量消耗')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 完成时间对比
        axes[1, 0].bar(strategies_list, times, color='lightgreen', alpha=0.7)
        axes[1, 0].set_title('完成时间对比')
        axes[1, 0].set_ylabel('完成时间 (s)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 效率散点图
        axes[1, 1].scatter(friction_wastes, energies, c='purple', s=100, alpha=0.7)
        for i, strategy in enumerate(strategies_list):
            axes[1, 1].annotate(strategy, (friction_wastes[i], energies[i]), 
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[1, 1].set_xlabel('摩擦浪费比值')
        axes[1, 1].set_ylabel('能量消耗')
        axes[1, 1].set_title('效率分析')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 打印比较总结
        print(f"\n策略比较总结:")
        print(f"{'策略':<15} {'摩擦浪费':<12} {'能量消耗':<12} {'完成时间':<12} {'最终距离':<12}")
        print("-" * 70)
        for strategy in strategies_list:
            data = results[strategy]
            print(f"{strategy:<15} {data['friction_waste']:<12.4f} {data['energy']:<12.3f} {data['time']:<12.3f} {data['distance']:<12.3f}")
        
        # 找到最佳策略
        best_friction_strategy = min(strategies_list, key=lambda s: results[s]['friction_waste'])
        print(f"\n摩擦浪费最少的策略: {best_friction_strategy}")
        print(f"摩擦浪费比值: {results[best_friction_strategy]['friction_waste']:.4f}")

# ==================== 主程序 ====================

if __name__ == "__main__":
    # 设置抽屉参数（使用全局参数）
    drawer_params = Dy.DrawerParams(
        length=DRAWER_LENGTH,
        width=DRAWER_WIDTH,
        handle_width=HANDLE_WIDTH,
        mass=DRAWER_MASS,
        Izz=DRAWER_IZZ,
        wall_gap=WALL_GAP
    )
    
    # 运行摩擦功浪费优化（使用全局参数）
    print("开始摩擦功浪费优化，参数设置：")
    print(f"  控制点数量: {N_CONTROL_POINTS}")
    print(f"  优化调用次数: {N_CALLS}")
    print(f"  仿真时间: {SIMULATION_TIME}秒")
    print(f"  初始点数量: {N_INITIAL_POINTS}")
    print(f"  核函数类型: {KERNEL_TYPE}")
    print(f"  目标距离: {TARGET_DISTANCE}m")
    print("-" * 60)
    
    result, optimizer = friction_waste_optimizer(
        drawer_params=drawer_params,
        target_distance=TARGET_DISTANCE,
        n_control_points=N_CONTROL_POINTS,
        n_calls=N_CALLS,
        kernel_type=KERNEL_TYPE,
        verbose=True
    )
    
    # 可视化结果
    print("\n生成可视化图表...")
    visualize_friction_waste_result(optimizer, result)
    
    # 与其他策略比较
    compare_friction_waste_strategies(optimizer, result, TARGET_DISTANCE)
    
    print("\n摩擦功浪费优化测试完成！")