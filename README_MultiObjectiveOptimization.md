# 多目标抽屉优化模块 (MultiObjectiveOptimization.py)

## 概述

这是一个高级的多目标优化模块，专门用于抽屉拉出动力学系统的参数优化。该模块实现了基于NSGA-II算法的帕累托前沿优化，能够同时优化时间效率和能量效率。

## 主要特性

### 🎯 核心功能
- **多目标优化**: 同时优化时间和能量消耗
- **帕累托前沿**: 找到时间-能量权衡的最优解集合
- **自适应算法**: 根据收敛情况动态调整优化参数
- **性能分析**: 详细的解性能测试和比较

### 🔧 算法特性
- **NSGA-II算法**: 快速非支配排序和拥挤距离计算
- **SBX交叉**: 模拟二进制交叉操作
- **多项式变异**: 保持解的多样性
- **自适应收敛**: 基于超体积指标的早停机制

### 📊 可视化功能
- **帕累托前沿图**: 显示时间-能量权衡关系
- **参数分布图**: 最优参数的空间分布
- **收敛历史**: 优化过程的动态变化
- **3D参数空间**: 三维参数关系可视化

### 💾 数据管理
- **结果保存/加载**: 支持优化结果的持久化存储
- **日志记录**: 详细的优化过程日志
- **性能统计**: 完整的优化统计信息

## 快速开始

### 基本使用

```python
import Dynamics as Dy
import MultiObjectiveOptimization as MOO

# 1. 创建抽屉系统
params = Dy.DrawerParams(
    length=0.4,      # 抽屉长度 (m)
    width=0.3,       # 抽屉宽度 (m)
    handle_width=0.05,  # 把手位置 (m)
    wall_gap=0.01,   # 墙壁间隙 (m)
    mass=1.0,        # 抽屉质量 (kg)
    Izz=0.1,         # 转动惯量 (kg·m²)
    friction_constant=0.1  # 摩擦系数
)

drawer_system = Dy.DrawerDynamics2D(params)

# 2. 创建优化器
optimizer = MOO.AdvancedMultiObjectiveOptimizer(
    drawer_system, 
    target_distance=0.3  # 目标拉出距离 (m)
)

# 3. 设置参数范围
param_ranges = MOO.create_parameter_ranges(
    b_range=(0.5, 5.0),    # 时间系数范围
    c_range=(0.2, 2.0),    # 常数项范围
    deg_range=(-15, 15)    # 角度范围 (度)
)

# 4. 运行优化
pareto_front, pareto_history = optimizer.pareto_optimization(
    param_ranges,
    population_size=50,
    generations=100,
    objective_type='improved'
)

# 5. 分析结果
analysis = optimizer.analyze_pareto_front(pareto_front)
optimizer.visualize_results(pareto_front, pareto_history)
```

### 使用完整优化套件

```python
# 一键运行完整优化流程
results = MOO.run_optimization_suite(
    drawer_system,
    target_distance=0.3,
    param_ranges=None,  # 使用默认范围
    save_results=True   # 自动保存结果
)

# 获取结果
optimizer = results['optimizer']
pareto_front = results['pareto_front']
analysis_results = results['analysis_results']
stats = results['stats']
```

## 详细功能说明

### 1. 目标函数

模块提供两种目标函数：

#### 原始目标函数 (`objective_function_raw`)
- 返回实际的时间和功耗值
- 适用于需要具体数值的场景

#### 改进目标函数 (`improved_objective_function`)
- 返回相对于理论最优值的效率损失
- 无量纲化，便于多目标优化
- 推荐用于帕累托优化

### 2. 优化算法

#### 标准帕累托优化 (`pareto_optimization`)
```python
pareto_front, history = optimizer.pareto_optimization(
    param_ranges,
    population_size=40,    # 种群大小
    generations=50,        # 迭代代数
    objective_type='improved'  # 目标函数类型
)
```

#### 自适应优化 (`adaptive_optimization`)
```python
pareto_front, history, hv_history = optimizer.adaptive_optimization(
    param_ranges,
    max_generations=100,        # 最大代数
    convergence_threshold=1e-6, # 收敛阈值
    patience=10                 # 早停耐心值
)
```

### 3. 解的分析和测试

#### 性能测试
```python
# 测试单个解
result = optimizer.test_solution(solution, detailed=True)
print(f"到达时间: {result['time_to_reach']:.3f} s")
print(f"总功耗: {result['total_work']:.3f} J")
print(f"最大速度: {result['max_velocity']:.3f} m/s")
```

#### 解的比较
```python
# 比较多个解
solutions = [time_best, energy_best, balance_best]
labels = ['时间最优', '能效最优', '平衡最优']
comparison = optimizer.compare_solutions(solutions, labels)
```

### 4. 结果保存和加载

#### 保存结果
```python
optimizer.save_results(pareto_front, pareto_history, "my_results.npz")
```

#### 加载结果
```python
loaded_data = optimizer.load_results("my_results.npz")
pareto_front = loaded_data['pareto_front']
pareto_history = loaded_data['pareto_history']
```

### 5. 可视化

#### 基本可视化
```python
# 显示帕累托前沿和参数分布
fig = optimizer.visualize_results(pareto_front, pareto_history)
```

#### 优化过程可视化
```python
# 显示收敛历史和统计信息
stats = optimizer.get_optimization_statistics(pareto_history)
fig = optimizer.visualize_optimization_progress(pareto_history, stats)
```

## 参数说明

### 抽屉系统参数 (DrawerParams)
- `length`: 抽屉长度 (m)
- `width`: 抽屉宽度 (m)
- `handle_width`: 把手到中心线距离 (m)
- `wall_gap`: 抽屉边缘到墙壁距离 (m)
- `mass`: 抽屉质量 (kg)
- `Izz`: 绕z轴转动惯量 (kg·m²)
- `friction_constant`: 摩擦系数
- `contact_stiffness`: 接触刚度 (N/m)

### 优化参数
- `b`: 力的时间系数 (N/s)
- `c`: 力的常数项 (N)
- `deg`: 力的角度 (度)

### 优化算法参数
- `population_size`: 种群大小 (推荐: 40-60)
- `generations`: 迭代代数 (推荐: 50-100)
- `convergence_threshold`: 收敛阈值 (推荐: 1e-6)
- `patience`: 早停耐心值 (推荐: 10-20)

## 输出结果解释

### 帕累托前沿解
每个解包含以下信息：
- `b`, `c`, `deg`: 优化参数
- `objectives`: 目标函数值 [时间损失, 能效损失]
- `rank`: 非支配排序等级
- `distance`: 拥挤距离

### 性能测试结果
- `time_to_reach`: 到达目标距离的时间 (s)
- `total_work`: 总功耗 (J)
- `max_velocity`: 最大速度 (m/s)
- `max_acceleration`: 最大加速度 (m/s²)
- `max_force`: 最大力 (N)
- `trajectory_smoothness`: 轨迹平滑度
- `time_efficiency`: 时间效率
- `energy_efficiency`: 能量效率

### 优化统计
- `generations`: 总代数
- `front_sizes`: 各代前沿大小
- `hypervolumes`: 超体积历史
- `diversity_metrics`: 多样性指标

## 最佳实践

### 1. 参数范围设置
```python
# 根据物理约束设置合理范围
param_ranges = {
    'b': (0.1, 10.0),    # 避免过小或过大的力系数
    'c': (0.1, 5.0),     # 确保有足够的初始力
    'deg': (-30, 30)     # 限制在合理的角度范围内
}
```

### 2. 优化参数调整
```python
# 对于复杂问题，增加种群大小和代数
pareto_front, history = optimizer.pareto_optimization(
    param_ranges,
    population_size=60,   # 增加多样性
    generations=150,      # 更多迭代
    objective_type='improved'
)
```

### 3. 结果分析
```python
# 总是分析帕累托前沿
analysis = optimizer.analyze_pareto_front(pareto_front)

# 测试关键解的性能
key_solutions = [
    analysis['time_best'],
    analysis['energy_best'], 
    analysis['balance_best']
]

for i, sol in enumerate(key_solutions):
    print(f"\n解 {i+1} 性能测试:")
    optimizer.test_solution(sol, detailed=False)
```

## 故障排除

### 常见问题

1. **仿真失败 (inf 结果)**
   - 检查参数范围是否合理
   - 确保力参数不会导致系统不稳定
   - 尝试减小时间步长或调整积分方法

2. **优化收敛慢**
   - 增加种群大小
   - 调整交叉和变异概率
   - 检查目标函数是否平滑

3. **内存不足**
   - 减少种群大小或代数
   - 使用较大的时间步长
   - 定期清理中间结果

### 性能优化建议

1. **并行化**: 目标函数评估可以并行化
2. **缓存**: 对相同参数的结果进行缓存
3. **早停**: 使用自适应优化避免过度计算
4. **参数预筛选**: 先用粗糙搜索确定有效范围

## 扩展功能

### 自定义目标函数
```python
def custom_objective(self, params):
    # 实现自定义的目标函数
    time_raw, work_raw = self.objective_function_raw(params)
    
    # 添加额外的约束或目标
    smoothness_penalty = self.calculate_smoothness_penalty(params)
    
    return time_raw + smoothness_penalty, work_raw

# 替换默认目标函数
optimizer.improved_objective_function = custom_objective
```

### 自定义可视化
```python
def custom_visualization(pareto_front):
    # 实现自定义的可视化
    import matplotlib.pyplot as plt
    
    times = [sol['objectives'][0] for sol in pareto_front]
    works = [sol['objectives'][1] for sol in pareto_front]
    
    plt.figure(figsize=(10, 6))
    plt.scatter(times, works, alpha=0.7)
    plt.xlabel('时间效率损失')
    plt.ylabel('能效损失')
    plt.title('自定义帕累托前沿')
    plt.show()
```

## 版本信息

- **版本**: 1.0.0
- **Python要求**: >= 3.7
- **依赖包**: numpy, matplotlib, scipy
- **兼容性**: 与Dynamics.py模块完全兼容

## 许可证

本模块遵循MIT许可证，可自由使用和修改。

---

*如有问题或建议，请联系开发团队。*