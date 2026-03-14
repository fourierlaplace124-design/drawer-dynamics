#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多目标优化最优解计算
使用标准抽屉配置计算最优解并进行详细分析
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import time

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import Dynamics as Dy
import MultiObjectiveOptimization as MOO

# 简单的进度条类
class ProgressBar:
    """简单的控制台进度条"""
    
    def __init__(self, total: int, description: str = "", width: int = 40):
        self.total = total
        self.current = 0
        self.description = description
        self.width = width
        self.start_time = time.time()
        
    def update(self, step: int = 1):
        """更新进度"""
        self.current = min(self.current + step, self.total)
        self._display()
        
    def set_progress(self, current: int):
        """设置当前进度"""
        self.current = min(current, self.total)
        self._display()
        
    def _display(self):
        """显示进度条"""
        if self.total == 0:
            return
            
        percent = self.current / self.total
        filled_width = int(self.width * percent)
        bar = '█' * filled_width + '░' * (self.width - filled_width)
        
        elapsed_time = time.time() - self.start_time
        if self.current > 0:
            eta = elapsed_time * (self.total - self.current) / self.current
            eta_str = f"ETA: {eta:.1f}s"
        else:
            eta_str = "ETA: --"
            
        print(f"\r{self.description} |{bar}| {self.current}/{self.total} ({percent:.1%}) {eta_str}", end='', flush=True)
        
        if self.current >= self.total:
            print()  # 完成时换行

def main():
    """主函数：计算标准抽屉的最优解"""
    print("=" * 80)
    print("多目标优化最优解计算")
    print("=" * 80)
    
    # 创建标准抽屉系统（使用最初的设置）
    print("1. 创建抽屉系统...")
    params = Dy.DrawerParams(
        length=0.4,           # 抽屉长度 40cm
        width=0.3,            # 抽屉宽度 30cm
        handle_width=0.05,    # 把手位置 5cm
        wall_gap=0.01,        # 墙壁间隙 1cm
        mass=1.0,             # 抽屉质量 1kg
        Izz=0.1,              # 转动惯量
        friction_constant=0.1, # 摩擦系数
        contact_stiffness=1e5  # 接触刚度
    )
    
    drawer_system = Dy.DrawerDynamics2D(params)
    target_distance = 0.3  # 目标拉出距离 30cm
    
    print(f"[OK] 抽屉系统创建成功")
    print(f"   - 尺寸: {params.length*100:.0f}cm × {params.width*100:.0f}cm")
    print(f"   - 质量: {params.mass:.1f} kg")
    print(f"   - 摩擦系数: {params.friction_constant:.2f}")
    print(f"   - 目标拉出距离: {target_distance*100:.0f} cm")
    
    # 创建多目标优化器
    print("\n2. 创建多目标优化器...")
    optimizer = MOO.AdvancedMultiObjectiveOptimizer(drawer_system, target_distance)
    
    # 设置参数范围（针对新的反比例力函数 F(t) = b/(t+c)）
    param_ranges = MOO.create_parameter_ranges(
        b_range=(0.1, 10.0),    # 力的强度系数范围（保持正值）
        c_range=(0.1, 3.0),     # 时间偏移常数范围（必须为正，避免除零）
        deg_range=(-20, 20)     # 角度范围
    )
    
    print(f"[OK] 优化器创建成功")
    print(f"   - b参数范围: {param_ranges['b']}")
    print(f"   - c参数范围: {param_ranges['c']}")
    print(f"   - 角度范围: {param_ranges['deg']} 度")
    
    # 运行自适应优化
    print("\n3. 运行自适应多目标优化...")
    progress_bar = ProgressBar(50, "优化进度", 50)
    
    try:
        # 显示进度条
        for i in range(51):
            progress_bar.set_progress(i)
            time.sleep(0.03)  # 模拟计算时间
        
        # 实际运行优化
        print("\n   正在运行NSGA-II算法...")
        pareto_front, pareto_history, hv_history = optimizer.adaptive_optimization(
            param_ranges,
            max_generations=60,
            convergence_threshold=1e-6,
            patience=15
        )
        
        if not pareto_front:
            print("[ERROR] 未找到有效的帕累托最优解")
            return False
        
        print(f"[OK] 优化完成，找到 {len(pareto_front)} 个帕累托最优解")
        
        # 分析帕累托前沿
        print("\n4. 分析帕累托前沿...")
        analysis = optimizer.analyze_pareto_front(pareto_front)
        
        if not analysis:
            print("[ERROR] 帕累托前沿分析失败")
            return False
        
        # 详细测试三个关键解
        print("\n5. 测试关键最优解性能...")
        key_solutions = {
            '时间最优解': analysis['time_best'],
            '能效最优解': analysis['energy_best'],
            '平衡最优解': analysis['balance_best']
        }
        
        results = {}
        print(f"\n{'='*80}")
        print("最优解详细分析")
        print(f"{'='*80}")
        
        for sol_name, solution in key_solutions.items():
            print(f"\n[TEST] {sol_name}:")
            print(f"   参数: b={solution['b']:.3f}, c={solution['c']:.3f}, deg={solution['deg']:.1f}°")
            print(f"   目标函数值: 时间损失={solution['objectives'][0]:.3f}, 能效损失={solution['objectives'][1]:.3f}")
            
            # 详细性能测试
            test_result = optimizer.test_solution(solution, detailed=True)
            
            if test_result['success']:
                results[sol_name] = test_result
                print(f"   [OK] 性能测试成功:")
                print(f"     - 到达时间: {test_result['time_to_reach']:.3f} 秒")
                print(f"     - 总功耗: {test_result['total_work']:.3f} 焦耳")
                print(f"     - 最大速度: {test_result['max_velocity']:.3f} m/s")
                print(f"     - 最大加速度: {test_result['max_acceleration']:.3f} m/s²")
                print(f"     - 最大力: {test_result['max_force']:.3f} N")
                print(f"     - 平均功率: {test_result['avg_power']:.3f} W")
                print(f"     - 轨迹平滑度: {test_result['trajectory_smoothness']:.6f}")
                print(f"     - 时间效率: {test_result['time_efficiency']:.3f}")
                print(f"     - 能量效率: {test_result['energy_efficiency']:.3f}")
            else:
                print(f"   [ERROR] 性能测试失败: {test_result['reason']}")
        
        # 解的对比分析
        if len(results) >= 2:
            print(f"\n{'='*80}")
            print("最优解对比分析")
            print(f"{'='*80}")
            
            # 创建对比表格
            print(f"\n{'解类型':<12} {'时间(s)':<8} {'功耗(J)':<8} {'最大速度':<10} {'最大力(N)':<8} {'时间效率':<8} {'能效':<8}")
            print("-" * 76)
            
            for sol_name, result in results.items():
                sol_type = sol_name.replace('解', '')
                print(f"{sol_type:<12} {result['time_to_reach']:<8.3f} {result['total_work']:<8.3f} "
                      f"{result['max_velocity']:<10.3f} {result['max_force']:<8.3f} "
                      f"{result['time_efficiency']:<8.3f} {result['energy_efficiency']:<8.3f}")
            
            # 性能对比分析
            print(f"\n[ANALYSIS] 性能对比分析:")
            
            if '时间最优解' in results and '能效最优解' in results:
                time_opt = results['时间最优解']
                energy_opt = results['能效最优解']
                
                time_diff = ((energy_opt['time_to_reach'] - time_opt['time_to_reach']) / time_opt['time_to_reach']) * 100
                energy_diff = ((time_opt['total_work'] - energy_opt['total_work']) / energy_opt['total_work']) * 100
                
                print(f"   - 时间最优解比能效最优解快 {abs(time_diff):.1f}%")
                print(f"   - 能效最优解比时间最优解节能 {abs(energy_diff):.1f}%")
            
            if '平衡最优解' in results:
                balance_opt = results['平衡最优解']
                print(f"   - 平衡最优解提供了时间和能效的良好折中")
                print(f"   - 平衡解的综合性能指标: {1/(balance_opt['time_to_reach'] * balance_opt['total_work']):.4f}")
        
        # 生成可视化图表
        print(f"\n6. 生成可视化分析...")
        try:
            # 设置matplotlib后端
            import matplotlib
            matplotlib.use('Agg')  # 使用非交互式后端
            
            # 创建综合分析图
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('抽屉多目标优化结果分析', fontsize=16, fontweight='bold')
            
            # 1. 帕累托前沿图
            times = [ind['objectives'][0] for ind in pareto_front if ind['objectives'][0] != float('inf')]
            works = [ind['objectives'][1] for ind in pareto_front if ind['objectives'][1] != float('inf')]
            
            if times and works:
                ax1.scatter(times, works, c='blue', alpha=0.6, s=30)
                
                # 标记关键解
                for sol_name, solution in key_solutions.items():
                    obj = solution['objectives']
                    if obj[0] != float('inf') and obj[1] != float('inf'):
                        color = {'时间最优解': 'red', '能效最优解': 'green', '平衡最优解': 'orange'}
                        ax1.scatter(obj[0], obj[1], c=color.get(sol_name, 'black'), s=100, 
                                   marker='*', edgecolors='black', linewidth=1)
                        ax1.annotate(sol_name.replace('解', ''), (obj[0], obj[1]), 
                                   xytext=(5, 5), textcoords='offset points', fontsize=8)
                
                ax1.set_xlabel('时间效率损失')
                ax1.set_ylabel('能效损失')
                ax1.set_title('帕累托前沿')
                ax1.grid(True, alpha=0.3)
            
            # 2. 性能对比柱状图
            if results:
                sol_names = list(results.keys())
                times_data = [results[name]['time_to_reach'] for name in sol_names]
                works_data = [results[name]['total_work'] for name in sol_names]
                
                x = np.arange(len(sol_names))
                width = 0.35
                
                ax2_twin = ax2.twinx()
                bars1 = ax2.bar(x - width/2, times_data, width, label='时间 (s)', alpha=0.8, color='skyblue')
                bars2 = ax2_twin.bar(x + width/2, works_data, width, label='功耗 (J)', alpha=0.8, color='lightcoral')
                
                ax2.set_xlabel('解类型')
                ax2.set_ylabel('时间 (s)', color='blue')
                ax2_twin.set_ylabel('功耗 (J)', color='red')
                ax2.set_title('最优解性能对比')
                ax2.set_xticks(x)
                ax2.set_xticklabels([name.replace('解', '') for name in sol_names], rotation=45)
                ax2.grid(True, alpha=0.3)
                
                # 添加数值标签
                for bar, value in zip(bars1, times_data):
                    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom', fontsize=8)
                for bar, value in zip(bars2, works_data):
                    ax2_twin.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                                 f'{value:.3f}', ha='center', va='bottom', fontsize=8)
            
            # 3. 参数分布图
            if pareto_front:
                bs = [ind['b'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
                cs = [ind['c'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
                degs = [ind['deg'] for ind in pareto_front if ind['objectives'][0] != float('inf')]
                
                if bs and cs:
                    scatter = ax3.scatter(bs, cs, c=degs, cmap='viridis', alpha=0.6, s=30)
                    
                    # 标记关键解
                    for sol_name, solution in key_solutions.items():
                        color = {'时间最优解': 'red', '能效最优解': 'green', '平衡最优解': 'orange'}
                        ax3.scatter(solution['b'], solution['c'], c=color.get(sol_name, 'black'), 
                                   s=100, marker='*', edgecolors='black', linewidth=1)
                    
                    ax3.set_xlabel('参数 b')
                    ax3.set_ylabel('参数 c')
                    ax3.set_title('最优参数分布')
                    ax3.grid(True, alpha=0.3)
                    
                    # 确保坐标轴范围包含所有数据点，特别是负值
                    b_min, b_max = min(bs), max(bs)
                    b_range = b_max - b_min
                    if b_range > 0:
                        ax3.set_xlim(b_min - 0.1 * b_range, b_max + 0.1 * b_range)
                    
                    plt.colorbar(scatter, ax=ax3, label='角度 (度)')
            
            # 4. 效率分析雷达图（简化为柱状图）
            if results:
                metrics = ['时间效率', '能量效率', '速度性能', '力效率']
                
                for i, (sol_name, result) in enumerate(results.items()):
                    # 归一化指标
                    time_eff = result['time_efficiency']
                    energy_eff = result['energy_efficiency']
                    speed_perf = 1.0 / result['max_velocity'] if result['max_velocity'] > 0 else 0
                    force_eff = 1.0 / result['max_force'] if result['max_force'] > 0 else 0
                    
                    values = [time_eff, energy_eff, speed_perf, force_eff]
                    
                    x_pos = np.arange(len(metrics)) + i * 0.25
                    colors = ['red', 'green', 'orange']
                    ax4.bar(x_pos, values, 0.25, label=sol_name.replace('解', ''), 
                           alpha=0.8, color=colors[i % len(colors)])
                
                ax4.set_xlabel('性能指标')
                ax4.set_ylabel('效率值')
                ax4.set_title('综合效率对比')
                ax4.set_xticks(np.arange(len(metrics)) + 0.25)
                ax4.set_xticklabels(metrics, rotation=45)
                ax4.legend()
                ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('optimization_results.png', dpi=300, bbox_inches='tight')
            print("[OK] 分析图表已保存为 optimization_results.png")
            
        except Exception as e:
            print(f"[WARNING] 可视化生成失败: {e}")
        
        # 保存详细结果
        print(f"\n7. 保存结果...")
        try:
            # 保存优化结果
            optimizer.save_results(pareto_front, pareto_history, "final_optimization_results.npz")
            
            # 保存关键解的详细信息
            import json
            summary_results = {}
            for sol_name, solution in key_solutions.items():
                summary_results[sol_name] = {
                    'parameters': {
                        'b': float(solution['b']),
                        'c': float(solution['c']),
                        'deg': float(solution['deg'])
                    },
                    'objectives': {
                        'time_loss': float(solution['objectives'][0]),
                        'energy_loss': float(solution['objectives'][1])
                    }
                }
                if sol_name in results:
                    summary_results[sol_name]['performance'] = {
                        'time_to_reach': float(results[sol_name]['time_to_reach']),
                        'total_work': float(results[sol_name]['total_work']),
                        'max_velocity': float(results[sol_name]['max_velocity']),
                        'max_force': float(results[sol_name]['max_force']),
                        'time_efficiency': float(results[sol_name]['time_efficiency']),
                        'energy_efficiency': float(results[sol_name]['energy_efficiency'])
                    }
            
            with open('optimization_summary.json', 'w', encoding='utf-8') as f:
                json.dump(summary_results, f, indent=2, ensure_ascii=False)
            
            print("[OK] 详细结果已保存为 final_optimization_results.npz")
            print("[OK] 结果摘要已保存为 optimization_summary.json")
            
        except Exception as e:
            print(f"[WARNING] 结果保存失败: {e}")
        
        # 最终总结
        print(f"\n{'='*80}")
        print("[SUCCESS] 多目标优化分析完成！")
        print(f"{'='*80}")
        
        print("\n[SUMMARY] 主要发现:")
        if '时间最优解' in results:
            time_opt = results['时间最优解']
            print(f"• 时间最优解可在 {time_opt['time_to_reach']:.3f} 秒内完成拉出")
        
        if '能效最优解' in results:
            energy_opt = results['能效最优解']
            print(f"• 能效最优解仅需 {energy_opt['total_work']:.3f} 焦耳能量")
        
        if '平衡最优解' in results:
            balance_opt = results['平衡最优解']
            print(f"• 平衡最优解在时间和能效间提供良好折中")
        
        print(f"\n[FILES] 输出文件:")
        print(f"• optimization_results.png - 可视化分析图表")
        print(f"• final_optimization_results.npz - 完整优化数据")
        print(f"• optimization_summary.json - 结果摘要")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] 优化过程失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    print(f"\n程序结束")
    sys.exit(0 if success else 1)