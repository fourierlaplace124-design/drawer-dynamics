import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import Visualize as viz
import Visualize_Enhanced as viz_enhanced
import Dynamics as Dy


#Process 1 - 统一使用米作为长度单位
drawer_length = 0.40  # 40cm = 0.40m (沿x方向，拉出方向)
drawer_width = 0.30   # 30cm = 0.30m (沿y方向，垂直拉出方向)
theta_1 = 80
theta_2 = 30
distance = 0.300000001 # 45cm = 0.45m (两墙之间的距离)

force = 5 #N
m = 2 #kg
J_1 = 0.04 # 抽屉的转动惯量 (kg·m²) - 修正为合理数值
act_dis = 0.0 # 15cm = 0.15m
Lambda = drawer_width/2 - act_dis  # 把手到抽屉中心的距离
Wall_gap = (distance - drawer_width) / 2  # 墙壁间隙 = (墙间距离 - 抽屉宽度) / 2

# 修正初始条件 - 抽屉应该从原点附近开始
x_mass_ini = 0.0  # 抽屉中心x位置从原点开始
y_mass_ini = 0.0  # 抽屉中心y位置从原点开始
theta_0 = 0.0
vx_ini = 0.0
vy_ini = 0.0
O_0 = 0.0


params = Dy.DrawerParams(
    length=drawer_length,    # 沿拉出方向 (x方向) 的尺寸
    width=drawer_width,      # 垂直拉出方向 (y方向) 的尺寸
    handle_width=Lambda,     # 把手到抽屉中心的距离
    mass=m,
    Izz=J_1,
    wall_gap=Wall_gap
)

drawer_system = Dy.DrawerDynamics2D(params=params)


initial_conditions = (x_mass_ini , y_mass_ini , theta_0, vx_ini , vy_ini, O_0)
simulation_result = drawer_system.simulate(t_span=(0,0.5), initial_conditions=initial_conditions)


print('算完啦！')

# 1. 获取时间轴 (t_eval 的值)
time_points = simulation_result.t
    
# 2. 获取状态向量的历史记录
# simulation_result.y 是一个 6xN 的数组，N是时间点的数量
# 每一列代表一个时间点的状态 [x, y, theta, x_dot, y_dot, theta_dot]
state_history = simulation_result.y
    
# 3. 更方便地提取每个自由度的历史数据
x_history = state_history[0, :]
y_pos_history = state_history[1, :]
theta_z_history = state_history[2, :]
    
x_dot_history = state_history[3, :]
y_dot_history = state_history[4, :]
theta_z_dot_history = state_history[5, :]

# --- 使用这些信息 ---
    
# 打印一些结果来验证
print("仿真成功完成！")
print(f"共计算了 {len(time_points)} 个时间点。")
    
# 打印最后一个时间点的状态
print("x位置历史数据:")
#print(x_history)
print("y位置历史数据:")
#print(y_pos_history)
print('角度历史数据')
print(theta_z_history)

print("\n最后一个时间点的状态:")
print(f"  时间: {time_points[-1]:.2f} s")
print(f"  x 位置: {x_history[-1]:.4f} cm")
print(f"  y 位置: {y_pos_history[-1]:.4f} cm")
print(f"  theta_z 角度: {np.rad2deg(theta_z_history[-1]):.4f} 度")




# 使用增强版可视化
print("启动增强版动力学可视化...")
viz_enhanced.animate_drawer_dynamics_enhanced(
    drawer_system=drawer_system,
    simulation_result=simulation_result,
    time_points=time_points,
    show_walls=True,
    show_forces=True,
    show_contact_points=True,
    show_physics_info=True,
    show_velocity_field=False
)

# 显示物理量仪表板
print("显示物理量仪表板...")
viz_enhanced.create_physics_dashboard(
    drawer_system=drawer_system,
    simulation_result=simulation_result,
    time_points=time_points
)

# 创建三维参数分析图
print("创建三维参数分析图...")
viz_enhanced.create_3d_parameter_analysis(
    drawer_system=drawer_system,
    target_distance=0.05,  # 目标拉出距离20cm（减小）
    b_range=(-0.5, 0.5),   # b参数范围（缩小）
    c_range=(0.5, 1.0),   # c参数范围（缩小）
    grid_size=25          # 网格大小（进一步减小以加快计算）
)

