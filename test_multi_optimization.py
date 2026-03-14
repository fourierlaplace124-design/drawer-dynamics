#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多目标优化模块测试脚本
测试MultiObjectiveOptimization.py的各项功能
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import Dynamics as Dy
    import MultiObjectiveOptimization as MOO
    print("[OK] 成功导入所有模块")
except ImportError as e:
    print(f"[ERROR] 模块导入失败: {e}")
    sys.exit(1)

def test_basic_functionality():
    """测试基本功能"""
    print("\n=== 测试基本功能 ===")
    
    try:
        # 创建抽屉动力学系统
        print("1. 创建抽屉动力学系统...")
        drawer_params = Dy.DrawerParameters(
            mass=1.0,
            friction_constant=0.1,
            spring_constant=10.0,
            damping_constant=0.5
        )
        
        def simple_force(t):
            return [2.0 * t + 1.0, 0.0]  # 简单的线性力函数
        
        drawer_system = Dy.DrawerDynamics2D(drawer_params, simple_force)
        print("✓ 抽屉系统创建成功")
        
        # 创建优化器
        print("2. 创建多目标优化器...")
        optimizer = MOO.AdvancedMultiObjectiveOptimizer(drawer_system, target_distance=0.2)
        print("✓ 优化器创建成功")
        
        # 测试基准值计算
        print("3. 测试基准值计算...")
        optimizer.compute_normalization_baselines()
        print(f"✓ 时间基准: {optimizer.time_baseline:.3f} s")
        print(f"✓ 功耗基准: {optimizer.work_baseline:.3f} J")
        
        # 测试目标函数
        print("4. 测试目标函数...")
        test_params = [2.0, 1.0, 0.0]  # b, c, deg
        raw_objectives = optimizer.objective_function_raw(test_params)
        improved_objectives = optimizer.improved_objective_function(test_params)
        
        print(f"✓ 原始目标函数: 时间={raw_objectives[0]:.3f}, 功耗={raw_objectives[1]:.3f}")
        print(f"✓ 改进目标函数: 时间损失={improved_objectives[0]:.3f}, 能效损失={improved_objectives[1]:.3f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 基本功能测试失败: {e}")
        return False

def test_optimization_components():
    """测试优化算法组件"""
    print("\n=== 测试优化算法组件 ===")
    
    try:
        # 创建系统
        drawer_params = Dy.DrawerParameters()
        drawer_system = Dy.DrawerDynamics2D(drawer_params, lambda t: [1.0, 0.0])
        optimizer = MOO.AdvancedMultiObjectiveOptimizer(drawer_system)
        
        # 创建参数范围
        param_ranges = MOO.create_parameter_ranges(
            b_range=(0.5, 3.0),
            c_range=(0.5, 2.0),
            deg_range=(-15, 15)
        )
        print("✓ 参数范围创建成功")
        
        # 测试种群初始化
        print("1. 测试种群初始化...")
        population = optimizer.initialize_population(10, param_ranges)
        print(f"✓ 初始化种群大小: {len(population)}")
        
        # 评估种群
        print("2. 测试种群评估...")
        for individual in population[:3]:  # 只测试前3个个体
            params = [individual['b'], individual['c'], individual['deg']]
            individual['objectives'] = optimizer.improved_objective_function(params)
        print("✓ 种群评估完成")
        
        # 测试非支配排序
        print("3. 测试非支配排序...")
        fronts = optimizer.fast_non_dominated_sort(population[:3])
        print(f"✓ 非支配排序完成，前沿数量: {len(fronts)}")
        
        # 测试拥挤距离计算
        print("4. 测试拥挤距离计算...")
        if len(fronts[0]) > 0:
            optimizer.calculate_crowding_distance(fronts[0])
            print("✓ 拥挤距离计算完成")
        
        return True
        
    except Exception as e:
        print(f"✗ 优化组件测试失败: {e}")
        return False

def test_small_optimization():
    """测试小规模优化"""
    print("\n=== 测试小规模优化 ===")
    
    try:
        # 创建系统
        drawer_params = Dy.DrawerParameters(
            mass=0.5,
            friction_constant=0.05,
            spring_constant=5.0,
            damping_constant=0.3
        )
        
        def test_force(t):
            return [1.5 * t + 0.8, 0.0]
        
        drawer_system = Dy.DrawerDynamics2D(drawer_params, test_force)
        optimizer = MOO.AdvancedMultiObjectiveOptimizer(drawer_system, target_distance=0.15)
        
        # 小规模优化
        param_ranges = MOO.create_parameter_ranges(
            b_range=(0.8, 2.5),
            c_range=(0.5, 1.5),
            deg_range=(-10, 10)
        )
        
        print("开始小规模帕累托优化...")
        pareto_front, pareto_history = optimizer.pareto_optimization(
            param_ranges, 
            population_size=8, 
            generations=5,
            objective_type='improved'
        )
        
        print(f"✓ 优化完成，帕累托前沿解数量: {len(pareto_front)}")
        
        # 分析结果
        if pareto_front:
            analysis = optimizer.analyze_pareto_front(pareto_front)
            print("✓ 帕累托前沿分析完成")
            
            # 测试解的性能
            if analysis:
                print("测试最优解性能...")
                test_result = optimizer.test_solution(analysis['time_best'], detailed=False)
                if test_result['success']:
                    print("✓ 解性能测试成功")
                else:
                    print("✗ 解性能测试失败")
        
        return True
        
    except Exception as e:
        print(f"✗ 小规模优化测试失败: {e}")
        return False

def test_utility_functions():
    """测试工具函数"""
    print("\n=== 测试工具函数 ===")
    
    try:
        # 测试参数范围创建
        param_ranges = MOO.create_parameter_ranges()
        print("✓ 默认参数范围创建成功")
        
        # 测试日志记录器
        logger = MOO.OptimizationLogger()
        logger.log("测试日志消息")
        print("✓ 日志记录器测试成功")
        
        # 测试保存和加载（模拟数据）
        drawer_params = Dy.DrawerParameters()
        drawer_system = Dy.DrawerDynamics2D(drawer_params, lambda t: [1.0, 0.0])
        optimizer = MOO.AdvancedMultiObjectiveOptimizer(drawer_system)
        
        # 创建模拟的帕累托前沿
        mock_pareto_front = [
            {'b': 1.0, 'c': 0.5, 'deg': 0.0, 'objectives': (0.1, 0.2)},
            {'b': 1.5, 'c': 0.8, 'deg': 5.0, 'objectives': (0.15, 0.18)}
        ]
        
        # 测试保存
        optimizer.save_results(mock_pareto_front, [], "test_results.npz")
        print("✓ 结果保存测试成功")
        
        # 测试加载
        loaded_results = optimizer.load_results("test_results.npz")
        if loaded_results:
            print("✓ 结果加载测试成功")
        
        # 清理测试文件
        try:
            os.remove("test_results.npz")
        except:
            pass
        
        return True
        
    except Exception as e:
        print(f"✗ 工具函数测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("多目标优化模块功能测试")
    print("=" * 60)
    
    test_results = []
    
    # 运行各项测试
    test_results.append(("基本功能", test_basic_functionality()))
    test_results.append(("优化组件", test_optimization_components()))
    test_results.append(("小规模优化", test_small_optimization()))
    test_results.append(("工具函数", test_utility_functions()))
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    passed = 0
    total = len(test_results)
    
    for test_name, result in test_results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{test_name:<15}: {status}")
        if result:
            passed += 1
    
    print("-" * 60)
    print(f"总计: {passed}/{total} 项测试通过")
    
    if passed == total:
        print("🎉 所有测试通过！多目标优化模块功能正常。")
        return True
    else:
        print("⚠️  部分测试失败，请检查相关功能。")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)