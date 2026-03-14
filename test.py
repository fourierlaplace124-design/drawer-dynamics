import Dynamics as Dy
from gaussian_process_force_optimizer import GaussianProcessForceOptimizer
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def single_objective_energy_optimizer(drawer_params, target_distance=0.30, 
                                    n_control_points=6, n_calls=50, 
                                    kernel_type='matern', verbose=True):
    """
    单目标优化器 - 专门优化能量消耗
    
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
    print("单目标高斯过程优化器 - 能量最小化")
    print("=" * 60)
    print(f"目标: 最小化能量消耗")
    print(f"控制点数量: {n_control_points}")
    print(f"核函数类型: {kernel_type}")
    print(f"优化迭代次数: {n_calls}")
    print("-" * 60)
    
    # 创建优化器（极速模式：进一步减少仿真时间）
    optimizer = GaussianProcessForceOptimizer(
        drawer_params=drawer_params,
        target_distance=target_distance,
        simulation_time=0.5,  # 进一步减少到0.5秒
        n_control_points=n_control_points,
        kernel_type=kernel_type
    )
    
    # 定义优化空间
    optimization_space = []
    
    # x方向力的控制点 (缩小范围以提高收敛速度)
    for i in range(n_control_points):
        optimization_space.append(Real(-10.0, 15.0, name=f'fx_{i}'))
    
    # y方向力的控制点 (缩小范围，主要用于纠偏)
    for i in range(n_control_points):
        optimization_space.append(Real(-5.0, 5.0, name=f'fy_{i}'))
    
    print(f"优化空间维度: {len(optimization_space)}")
    
    # 创建进度条
    progress_bar = tqdm(total=n_calls, desc="优化进度",
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
    
    # 存储优化历史
    optimization_history = []
    best_value = float('inf')
    start_time = time.time()
    
    # 单目标函数：只优化能量消耗（添加快速失败机制）
    @use_named_args(optimization_space)
    def energy_objective(**params):
        control_values = list(params.values())
        
        # 更新进度条
        energy_objective.call_count += 1
        current_time = time.time()
        elapsed_time = current_time - start_time
        eval_start_time = time.time()
        
        try:
            # 快速检查：如果力值过大，直接返回惩罚
            max_force = max(abs(f) for f in control_values)
            if max_force > 25.0:  # 力值过大的快速筛选
                result_value = 1e6
                status = "力值过大"
            else:
                # 运行仿真
                simulation_result = optimizer.simulate_with_control_values(control_values)
                
                # 检查仿真稳定性
                if simulation_result is None or not optimizer.is_simulation_stable(simulation_result):
                    result_value = 1e6
                    status = "不稳定"
                else:
                    # 计算能量消耗
                    energy = optimizer.calculate_energy_consumption(simulation_result, control_values)
                    
                    # 检查是否达到目标距离
                    final_distance = simulation_result.y[0, -1]
                    
                    # 简化的距离约束惩罚
                    if final_distance < target_distance * 0.85:  # 稍微放宽约束
                        distance_penalty = (target_distance - final_distance) * 500  # 减少惩罚强度
                        result_value = energy + distance_penalty
                        status = f"距离不足({final_distance:.3f}m)"
                    else:
                        # 简化：移除平滑度惩罚以加速计算
                        result_value = energy
                        status = f"成功({final_distance:.3f}m)"
            
            # 记录历史
            optimization_history.append({
                'iteration': energy_objective.call_count,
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
                '当前值': f'{result_value:.1f}',
                '最佳值': f'{best_value:.1f}',
                '评估时间': f'{eval_time:.2f}s',
                '状态': status[:8]  # 截断状态信息以节省空间
            })
            
            return result_value
            
        except Exception as e:
            # 记录失败
            optimization_history.append({
                'iteration': energy_objective.call_count,
                'value': 1e6,
                'elapsed_time': elapsed_time,
                'status': f"失败: {str(e)[:20]}"
            })
            
            progress_bar.update(1)
            progress_bar.set_postfix({
                '当前值': '失败',
                '最佳值': f'{best_value:.3f}',
                '状态': '仿真失败'
            })
            
            return 1e6
    
    # 添加调用计数器
    energy_objective.call_count = 0
    
    print("\n开始优化...")
    print("-" * 60)
    
    try:
        # 运行贝叶斯优化（极速模式：最少初始点）
        result = gp_minimize(
            func=energy_objective,
            dimensions=optimization_space,
            n_calls=n_calls,
            n_initial_points=4,  # 固定为4个初始点，极速模式
            acq_func='EI',  # Expected Improvement
            random_state=42,
            verbose=False
        )
    finally:
        # 确保进度条关闭
        progress_bar.close()
        
        total_time = time.time() - start_time
        
        print("\n优化完成!")
        print("=" * 60)
        print(f"最优能量消耗: {result.fun:.3f}")
        print(f"优化调用次数: {len(result.func_vals)}")
        print(f"总用时: {total_time:.1f} 秒")
        print(f"平均每次评估: {total_time/len(result.func_vals):.2f} 秒")
        
        # 显示优化统计
        successful_evals = [h for h in optimization_history if h['value'] < 1e5]
        failed_evals = len(optimization_history) - len(successful_evals)
        
        print(f"\n优化统计:")
        print(f"  成功评估: {len(successful_evals)}/{len(optimization_history)}")
        print(f"  失败评估: {failed_evals}")
        print(f"  成功率: {len(successful_evals)/len(optimization_history)*100:.1f}%")
        
        if successful_evals:
            values = [h['value'] for h in successful_evals]
            print(f"  最佳值: {min(values):.3f}")
            print(f"  平均值: {np.mean(values):.3f}")
            print(f"  标准差: {np.std(values):.3f}")
        
        # 验证最优解
        print("\n验证最优解...")
        best_sim = optimizer.simulate_with_control_values(result.x)
        if best_sim is not None:
            best_energy = optimizer.calculate_energy_consumption(best_sim, result.x)
            best_time = optimizer.calculate_completion_time(best_sim)
            best_distance = best_sim.y[0, -1]
            
            print(f"验证结果:")
            print(f"  能量消耗: {best_energy:.3f}")
            print(f"  完成时间: {best_time:.3f} s")
            print(f"  最终距离: {best_distance:.3f} m")
            print(f"  目标达成: {'是' if best_distance >= target_distance * 0.9 else '否'}")
        
        # 将优化历史添加到结果中
        result.optimization_history = optimization_history
        
        return result, optimizer

def visualize_single_objective_result(optimizer, result):
    """可视化单目标优化结果"""
    
    # 设置最优参数
    fx_values = result.x[:optimizer.n_control_points]
    fy_values = result.x[optimizer.n_control_points:]
    optimizer.fit_gp_forces(fx_values, fy_values)
    
    # 运行最优策略仿真
    best_sim = optimizer.simulate_with_control_values(result.x)
    
    if best_sim is None:
        print("无法可视化：最优解仿真失败")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('单目标优化结果 - 能量最小化', fontsize=16, fontweight='bold')
    
    # 1. 最优力函数
    t_plot = np.linspace(0, optimizer.simulation_time, 200)
    fx_pred, fy_pred = optimizer.predict_force_at_time(t_plot)
    
    axes[0, 0].plot(t_plot, fx_pred, 'b-', linewidth=2, label='Fx (GP预测)')
    axes[0, 0].plot(t_plot, fy_pred, 'r-', linewidth=2, label='Fy (GP预测)')
    axes[0, 0].scatter(optimizer.control_times, fx_values, c='blue', s=60, zorder=5, label='Fx 控制点')
    axes[0, 0].scatter(optimizer.control_times, fy_values, c='red', s=60, zorder=5, label='Fy 控制点')
    axes[0, 0].set_title('最优力函数')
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
    axes[0, 2].plot(result.func_vals, 'bo-', markersize=4)
    axes[0, 2].set_title('优化收敛过程')
    axes[0, 2].set_xlabel('迭代次数')
    axes[0, 2].set_ylabel('能量消耗')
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
    
    # 6. 抽屉轨迹
    axes[1, 2].plot(best_sim.y[0, :], best_sim.y[1, :], 'b-', linewidth=2)
    axes[1, 2].scatter([0], [0], c='green', s=100, marker='o', label='起点')
    axes[1, 2].scatter([best_sim.y[0, -1]], [best_sim.y[1, -1]], c='red', s=100, marker='*', label='终点')
    axes[1, 2].set_title('抽屉运动轨迹')
    axes[1, 2].set_xlabel('x位移 (m)')
    axes[1, 2].set_ylabel('y位移 (m)')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].axis('equal')
    
    plt.tight_layout()
    plt.show()

def compare_with_baseline(optimizer, result, target_distance):
    """与基准策略比较"""
    
    print("\n" + "=" * 60)
    print("与基准策略比较")
    print("=" * 60)
    
    # 基准策略：恒定力
    baseline_values = [8.0] * optimizer.n_control_points + [0.0] * optimizer.n_control_points
    
    print("运行基准策略仿真（恒定力）...")
    baseline_sim = optimizer.simulate_with_control_values(baseline_values)
    
    print("运行最优策略仿真...")
    optimal_sim = optimizer.simulate_with_control_values(result.x)
    
    if baseline_sim is None or optimal_sim is None:
        print("仿真失败，无法比较")
        return
    
    # 计算性能指标
    baseline_energy = optimizer.calculate_energy_consumption(baseline_sim, baseline_values)
    optimal_energy = optimizer.calculate_energy_consumption(optimal_sim, result.x)
    
    baseline_time = optimizer.calculate_completion_time(baseline_sim)
    optimal_time = optimizer.calculate_completion_time(optimal_sim)
    
    baseline_distance = baseline_sim.y[0, -1]
    optimal_distance = optimal_sim.y[0, -1]
    
    # 打印比较结果
    print(f"\n性能比较:")
    print(f"{'策略':<12} {'能量消耗':<12} {'完成时间':<12} {'最终距离':<12} {'目标达成':<8}")
    print("-" * 60)
    print(f"{'基准策略':<12} {baseline_energy:<12.3f} {baseline_time:<12.3f} {baseline_distance:<12.3f} {'是' if baseline_distance >= target_distance * 0.9 else '否':<8}")
    print(f"{'最优策略':<12} {optimal_energy:<12.3f} {optimal_time:<12.3f} {optimal_distance:<12.3f} {'是' if optimal_distance >= target_distance * 0.9 else '否':<8}")
    
    # 计算改进百分比
    if baseline_energy > 0:
        energy_improvement = (baseline_energy - optimal_energy) / baseline_energy * 100
        print(f"\n能量消耗改进: {energy_improvement:.1f}%")
    
    if baseline_time > 0 and optimal_time < 1e5:
        time_change = (optimal_time - baseline_time) / baseline_time * 100
        print(f"时间变化: {time_change:+.1f}%")

def quick_test_simulation(drawer_params):
    """快速测试仿真是否正常工作"""
    print("=" * 60)
    print("快速仿真测试")
    print("=" * 60)
    
    # 创建简单的优化器进行测试
    test_optimizer = GaussianProcessForceOptimizer(
        drawer_params=drawer_params,
        target_distance=0.30,
        simulation_time=0.3,  # 很短的测试时间
        n_control_points=3,   # 很少的控制点
        kernel_type='matern'
    )
    
    # 测试简单的控制值
    test_values = [5.0, 8.0, 5.0, 0.0, 0.0, 0.0]  # 3个fx + 3个fy
    
    print("测试基础仿真功能...")
    start_time = time.time()
    
    try:
        result = test_optimizer.simulate_with_control_values(test_values)
        elapsed = time.time() - start_time
        
        if result is not None:
            print(f"[成功] 仿真测试成功! 用时: {elapsed:.3f}秒")
            print(f"  最终距离: {result.y[0, -1]:.3f}m")
            print(f"  仿真稳定: {'是' if test_optimizer.is_simulation_stable(result) else '否'}")
            return True
        else:
            print(f"[失败] 仿真测试失败! 用时: {elapsed:.3f}秒")
            return False
            
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[异常] 仿真测试异常: {e}")
        print(f"  用时: {elapsed:.3f}秒")
        return False

# ==================== 主程序 ====================

if __name__ == "__main__":
    # 设置抽屉参数
    drawer_params = Dy.DrawerParams(
        length=0.40,        # 抽屉长度 (m)
        width=0.30,         # 抽屉宽度 (m)
        handle_width=0.15,  # 把手宽度 (m)
        mass=2.0,           # 抽屉质量 (kg)
        Izz=0.04,           # 转动惯量 (kg·m²)
        wall_gap=0.000001   # 墙壁间隙 (m)
    )
    
    # 首先进行快速测试
    print("开始系统检查...")
    if not quick_test_simulation(drawer_params):
        print("\n[错误] 基础仿真测试失败，请检查系统配置!")
        print("可能的问题：")
        print("  1. Dynamics模块配置问题")
        print("  2. 数值积分器设置问题")
        print("  3. 物理参数设置不合理")
        exit(1)
    
    print("\n[成功] 基础测试通过，系统正常!")
    
    # 运行单目标优化（极速模式）
    print("开始优化，极速模式参数设置：")
    print(f"  控制点数量: 3 (极速模式)")
    print(f"  优化调用次数: 15 (极速模式)")
    print(f"  仿真时间: 0.5秒 (极速模式)")
    print(f"  初始点数量: 4 (极速模式)")
    print("-" * 60)
    
    result, optimizer = single_objective_energy_optimizer(
        drawer_params=drawer_params,
        target_distance=0.30,
        n_control_points=3,  # 进一步减少到3
        n_calls=15,          # 进一步减少到15
        kernel_type='matern',
        verbose=True
    )
    
    # 可视化结果
    print("\n生成可视化图表...")
    visualize_single_objective_result(optimizer, result)
    
    # 与基准策略比较
    compare_with_baseline(optimizer, result, 0.30)
    
    print("\n单目标优化完成！")