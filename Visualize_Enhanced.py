import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 使用TkAgg后端
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import matplotlib.colors as colors
import matplotlib.cm as cm
from matplotlib.patches import FancyBboxPatch
import Dynamics as Dy

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def animate_drawer_dynamics_enhanced(
    drawer_system: Dy.DrawerDynamics2D,
    simulation_result,
    time_points,
    show_walls=True,
    show_forces=True,
    show_contact_points=True,
    show_physics_info=True,
    show_velocity_field=False,
    fixed_drawer_view=True
):
    """
    增强版抽屉动力学可视化
    
    Args:
        drawer_system: 抽屉动力学系统对象
        simulation_result: 仿真结果
        time_points: 时间点数组
        show_walls: 是否显示墙壁
        show_forces: 是否显示力矢量
        show_contact_points: 是否显示接触点
        show_physics_info: 是否显示物理信息面板
        show_velocity_field: 是否显示速度场
        fixed_drawer_view: 是否固定抽屉在屏幕中心（背景移动）
    """
    
    # 提取仿真数据
    state_history = simulation_result.y
    x_history = state_history[0, :]
    y_history = state_history[1, :]
    theta_history = state_history[2, :]
    x_dot_history = state_history[3, :]
    y_dot_history = state_history[4, :]
    theta_dot_history = state_history[5, :]
    
    # 获取系统参数
    params = drawer_system.params
    # 使用明确的变量名：
    # length = 沿拉出方向 (x方向)
    # width = 垂直拉出方向 (y方向)
    drawer_length = params.length  # x方向
    drawer_width = params.width    # y方向
    wall_positions = drawer_system.wall_positions
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # 设置固定的显示范围（以抽屉为中心）
    view_size = max(drawer_width, drawer_length) * 3
    ax.set_xlim(-view_size/2, view_size/2)
    ax.set_ylim(-view_size/2, view_size/2)
    ax.set_xlabel('相对X位置 (m)')
    ax.set_ylabel('相对Y位置 (m)')
    ax.set_title('抽屉动力学仿真 - 固定视角（抽屉居中）')
    
    # 创建抽屉的局部坐标（固定在原点）
    local_corners = np.array([
        [-drawer_length/2, -drawer_width/2],  # 左后角 (x-, y-)
        [drawer_length/2, -drawer_width/2],   # 右后角 (x+, y-)
        [drawer_length/2, drawer_width/2],    # 右前角 (x+, y+)
        [-drawer_length/2, drawer_width/2]    # 左前角 (x-, y+)
    ])
    
    # 创建图形对象
    drawer_patch = patches.Polygon(local_corners, closed=True,
                                 facecolor='lightblue', edgecolor='black',
                                 linewidth=2, alpha=0.8)
    ax.add_patch(drawer_patch)
    
    # 墙壁可视化（动态位置）
    wall_patches = []
    if show_walls:
        wall_height = 0.05
        wall_display_length = view_size  # 墙壁显示长度
        
        # 左墙（初始位置）
        left_wall = patches.Rectangle(
            (-wall_display_length/2, wall_positions[0] - wall_height/2),
            wall_display_length, wall_height,
            facecolor='gray', edgecolor='black', linewidth=2
        )
        # 右墙（初始位置）
        right_wall = patches.Rectangle(
            (-wall_display_length/2, wall_positions[1] - wall_height/2),
            wall_display_length, wall_height,
            facecolor='gray', edgecolor='black', linewidth=2
        )
        ax.add_patch(left_wall)
        ax.add_patch(right_wall)
        wall_patches = [left_wall, right_wall]
    
    # 力矢量箭头
    force_arrows = []
    if show_forces:
        # 外力箭头
        applied_force_arrow = ax.annotate('', xy=(0, 0), xytext=(0, 0),
                                        arrowprops=dict(arrowstyle='->', 
                                                      color='red', lw=3,
                                                      mutation_scale=20))
        # 约束力箭头
        constraint_force_arrow = ax.annotate('', xy=(0, 0), xytext=(0, 0),
                                           arrowprops=dict(arrowstyle='->', 
                                                         color='blue', lw=2,
                                                         mutation_scale=15))
        force_arrows = [applied_force_arrow, constraint_force_arrow]
    
    # 接触点标记
    contact_points = []
    if show_contact_points:
        for i in range(4):  # 四个角
            point = ax.plot([], [], 'ro', markersize=8, alpha=0.8)[0]
            contact_points.append(point)
    
    # 轨迹线
    trajectory_line, = ax.plot([], [], 'g--', linewidth=1, alpha=0.6, label='质心轨迹')
    corner_trajectory_line, = ax.plot([], [], 'm-', linewidth=1, alpha=0.6, label='角点轨迹')
    trajectory_points = []
    corner_trajectory_points = []
    
    # 物理信息文本框
    info_text = None
    if show_physics_info:
        info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, 
                          verticalalignment='top', fontsize=10,
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 速度场可视化（如果需要）
    velocity_quiver = None
    if show_velocity_field:
        velocity_quiver = ax.quiver([], [], [], [], scale=10, alpha=0.6)
    
    def init():
        trajectory_line.set_data([], [])
        corner_trajectory_line.set_data([], [])
        for point in contact_points:
            point.set_data([], [])
        if info_text:
            info_text.set_text('')
        return [drawer_patch, trajectory_line, corner_trajectory_line] + contact_points + force_arrows
    
    def update(frame):
        # 获取当前状态
        t = time_points[frame]
        x, y, theta = x_history[frame], y_history[frame], theta_history[frame]
        x_dot, y_dot, theta_dot = x_dot_history[frame], y_dot_history[frame], theta_dot_history[frame]
        
        if fixed_drawer_view:
            # 固定抽屉视角：抽屉保持在原点，只显示旋转
            cos_theta, sin_theta = np.cos(theta), np.sin(theta)
            R = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
            
            # 抽屉固定在原点，只旋转
            drawer_corners = []
            for corner in local_corners:
                rotated_corner = R @ corner
                drawer_corners.append(rotated_corner)
            drawer_patch.set_xy(drawer_corners)
            
            # 更新墙壁位置（相对于抽屉移动）
            if show_walls:
                wall_offset_x = -x  # 背景相对于抽屉的偏移
                wall_offset_y = -y
                
                # 左墙位置
                left_wall_y = wall_positions[0] + wall_offset_y
                right_wall_y = wall_positions[1] + wall_offset_y
                
                wall_patches[0].set_xy((wall_offset_x - view_size/2, left_wall_y - 0.025))
                wall_patches[1].set_xy((wall_offset_x - view_size/2, right_wall_y - 0.025))
            
            # 轨迹显示为相对于当前位置的历史轨迹
            if len(trajectory_points) > 50:  # 限制轨迹长度
                trajectory_points.pop(0)
            trajectory_points.append([0, 0])  # 抽屉始终在原点
            
            # 角点轨迹（相对坐标）
            corner_relative = R @ local_corners[2]  # 右前角
            if len(corner_trajectory_points) > 50:
                corner_trajectory_points.pop(0)
            corner_trajectory_points.append(corner_relative)
            
        else:
            # 传统视角：显示绝对坐标
            cos_theta, sin_theta = np.cos(theta), np.sin(theta)
            R = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
            
            # 计算抽屉四个角的全局坐标
            global_corners = []
            for corner in local_corners:
                rotated_corner = R @ corner
                global_corner = [x + rotated_corner[0], y + rotated_corner[1]]
                global_corners.append(global_corner)
            
            drawer_patch.set_xy(global_corners)
            
            # 更新轨迹
            trajectory_points.append([x, y])
            corner_trajectory_points.append(global_corners[2])
        
        # 更新轨迹线
        if len(trajectory_points) > 1:
            traj_array = np.array(trajectory_points)
            trajectory_line.set_data(traj_array[:, 0], traj_array[:, 1])
        
        if len(corner_trajectory_points) > 1:
            corner_traj_array = np.array(corner_trajectory_points)
            corner_trajectory_line.set_data(corner_traj_array[:, 0], corner_traj_array[:, 1])
        
        # 检查接触状态并更新接触点
        if show_contact_points:
            corner_contacts = drawer_system.check_wall_contact(x, y, theta)
            corner_names = ['left_back', 'right_back', 'right_front', 'left_front']
            
            for i, (point, name) in enumerate(zip(contact_points, corner_names)):
                if corner_contacts[name]:
                    if fixed_drawer_view:
                        # 固定视角：显示抽屉上的接触点
                        if 'drawer_corners' in locals():
                            point.set_data([drawer_corners[i][0]], [drawer_corners[i][1]])
                        else:
                            rotated_corner = R @ local_corners[i]
                            point.set_data([rotated_corner[0]], [rotated_corner[1]])
                    else:
                        # 传统视角：显示全局坐标的接触点
                        point.set_data([global_corners[i][0]], [global_corners[i][1]])
                    point.set_color('red')
                else:
                    point.set_data([], [])
        
        # 更新力矢量
        if show_forces:
            # 外力
            F_applied = drawer_system.applied_force(t, 30)
            force_scale = 0.05  # 调整缩放因子
            
            if fixed_drawer_view:
                # 固定视角：力矢量相对于抽屉显示
                handle_local = np.array([params.handle_width, 0])
                handle_pos_rotated = R @ handle_local
                
                applied_force_arrow.set_position(handle_pos_rotated)
                force_rotated = R @ np.array(F_applied)
                applied_force_arrow.xy = (handle_pos_rotated[0] + force_rotated[0] * force_scale,
                                        handle_pos_rotated[1] + force_rotated[1] * force_scale)
                
                # 约束力作用在质心（原点）
                constraint_force_arrow.set_position([0, 0])
            else:
                # 传统视角：全局坐标系下的力矢量
                handle_pos = [x + params.handle_width * cos_theta,
                             y + params.handle_width * sin_theta]
                
                applied_force_arrow.set_position(handle_pos)
                applied_force_arrow.xy = (handle_pos[0] + F_applied[0] * force_scale,
                                        handle_pos[1] + F_applied[1] * force_scale)
                
                constraint_force_arrow.set_position([x, y])
            
            # 计算约束力
            q = [x, y, theta]
            q_dot = [x_dot, y_dot, theta_dot]
            corner_contacts = drawer_system.check_wall_contact(x, y, theta)
            F_constraint = drawer_system.compute_corner_constraint_forces(
                q, q_dot, corner_contacts, F_applied
            )
            
            if fixed_drawer_view:
                constraint_force_arrow.xy = (F_constraint[0] * force_scale,
                                           F_constraint[1] * force_scale)
            else:
                constraint_force_arrow.xy = (x + F_constraint[0] * force_scale,
                                           y + F_constraint[1] * force_scale)
        
        # 更新物理信息
        if show_physics_info:
            speed = np.sqrt(x_dot**2 + y_dot**2)
            angular_speed = abs(theta_dot)
            
            # 计算接触状态
            corner_contacts = drawer_system.check_wall_contact(x, y, theta)
            contact_count = sum(corner_contacts.values())
            
            if fixed_drawer_view:
                info_str = f"""时间: {t:.2f} s
绝对位置: ({x:.3f}, {y:.3f}) m
角度: {np.degrees(theta):.1f}°
线速度: {speed:.3f} m/s
角速度: {np.degrees(angular_speed):.1f}°/s
接触点数: {contact_count}
外力: ({F_applied[0]:.2f}, {F_applied[1]:.2f}) N"""
            else:
                info_str = f"""时间: {t:.2f} s
位置: ({x:.3f}, {y:.3f}) m
角度: {np.degrees(theta):.1f}°
速度: {speed:.3f} m/s
角速度: {np.degrees(angular_speed):.1f}°/s
接触点数: {contact_count}
外力: ({F_applied[0]:.2f}, {F_applied[1]:.2f}) N"""
            
            if show_forces and 'F_constraint' in locals():
                info_str += f"\n约束力: ({F_constraint[0]:.2f}, {F_constraint[1]:.2f}) N"
                info_str += f"\n约束力矩: {F_constraint[2]:.2f} N·m"
            
            info_text.set_text(info_str)
        
        return [drawer_patch, trajectory_line, corner_trajectory_line] + contact_points + force_arrows
    
    # 创建动画
    ani = animation.FuncAnimation(
        fig, update, frames=len(time_points), init_func=init,
        interval=50, blit=False, repeat=True
    )
    
    # 添加图例
    legend_elements = [
        plt.Line2D([0], [0], color='g', linestyle='--', label='质心轨迹'),
        plt.Line2D([0], [0], color='m', linestyle='-', label='角点轨迹'),
    ]
    
    if show_forces:
        legend_elements.extend([
            plt.Line2D([0], [0], color='red', linewidth=3, label='外力'),
            plt.Line2D([0], [0], color='blue', linewidth=2, label='约束力')
        ])
    
    if show_contact_points:
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='red', 
                                        linestyle='None', markersize=8, label='接触点'))
    
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.show()
    
    return ani

def create_physics_dashboard(drawer_system, simulation_result, time_points):
    """
    创建物理分析图表，包含：
    1. 质心速度随时间变化图像
    2. 做的总功
    3. 拉出距离与所用的时间关系
    4. 角速度变化情况
    """
    from scipy.integrate import cumulative_trapezoid
    
    # 提取状态数据
    state_history = simulation_result.y
    x_history = state_history[0, :]  # x位置（拉出距离）
    y_history = state_history[1, :]  # y位置
    theta_history = state_history[2, :]  # 角度
    vx_history = state_history[3, :]  # x方向速度
    vy_history = state_history[4, :]  # y方向速度
    omega_history = state_history[5, :]  # 角速度
    
    # 计算质心速度大小
    v_magnitude = np.sqrt(vx_history**2 + vy_history**2)
    
    # 计算功率和总功
    force_applied = np.array([drawer_system.applied_force(t, 0) for t in time_points])
    force_x = force_applied[:, 0]
    force_y = force_applied[:, 1]
    
    # 瞬时功率 P = F·v
    power_x = force_x * vx_history
    power_y = force_y * vy_history
    total_power = power_x + power_y
    
    # 总功 W = ∫P dt
    if len(time_points) > 1:
        total_work = cumulative_trapezoid(total_power, time_points, initial=0)
    else:
        total_work = np.zeros_like(total_power)
    
    # 创建2x2子图布局
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('抽屉动力学物理量分析', fontsize=16, fontweight='bold')
    
    # 1. 质心速度随时间变化图像
    ax1.plot(time_points, vx_history, 'b-', linewidth=2, label='x方向速度')
    ax1.plot(time_points, vy_history, 'r-', linewidth=2, label='y方向速度')
    ax1.plot(time_points, v_magnitude, 'g-', linewidth=2, label='速度大小')
    ax1.set_xlabel('时间 (s)')
    ax1.set_ylabel('速度 (m/s)')
    ax1.set_title('质心速度随时间变化')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 添加速度统计信息
    max_speed = np.max(v_magnitude)
    avg_speed = np.mean(v_magnitude)
    ax1.text(0.02, 0.98, f'最大速度: {max_speed:.3f} m/s\n平均速度: {avg_speed:.3f} m/s',
             transform=ax1.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 2. 做的总功
    ax2.plot(time_points, total_work, 'purple', linewidth=2, label='总功')
    ax2.plot(time_points, total_power, 'orange', linewidth=1, alpha=0.7, label='瞬时功率')
    ax2.set_xlabel('时间 (s)')
    ax2.set_ylabel('功 (J) / 功率 (W)')
    ax2.set_title('做功分析')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 添加功的统计信息
    final_work = total_work[-1] if len(total_work) > 0 else 0
    max_power = np.max(total_power)
    ax2.text(0.02, 0.98, f'总功: {final_work:.3f} J\n最大功率: {max_power:.3f} W',
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 3. 拉出距离与所用的时间关系
    ax3.plot(time_points, x_history * 100, 'darkgreen', linewidth=2, label='拉出距离')  # 转换为cm显示
    ax3.set_xlabel('时间 (s)')
    ax3.set_ylabel('拉出距离 (cm)')
    ax3.set_title('拉出距离与时间关系')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 添加距离标记线
    target_distances = [10, 20, 30, 40, 50]  # cm
    for dist in target_distances:
        if np.max(x_history * 100) >= dist:
            # 找到达到该距离的时间
            idx = np.where(x_history * 100 >= dist)[0]
            if len(idx) > 0:
                time_to_reach = time_points[idx[0]]
                ax3.axhline(y=dist, color='red', linestyle='--', alpha=0.5)
                ax3.text(time_to_reach, dist, f'{dist}cm\n{time_to_reach:.2f}s',
                        ha='left', va='bottom', fontsize=8,
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7))
    
    # 添加距离统计信息
    max_distance = np.max(x_history) * 100
    final_distance = x_history[-1] * 100
    ax3.text(0.02, 0.98, f'最大距离: {max_distance:.1f} cm\n最终距离: {final_distance:.1f} cm',
             transform=ax3.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    # 4. 角速度变化情况
    ax4.plot(time_points, omega_history, 'red', linewidth=2, label='角速度')
    ax4.plot(time_points, np.degrees(theta_history), 'blue', linewidth=1, alpha=0.7, label='角度 (度)')
    ax4.set_xlabel('时间 (s)')
    ax4.set_ylabel('角速度 (rad/s) / 角度 (度)')
    ax4.set_title('角速度和角度变化')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # 添加角速度统计信息
    max_omega = np.max(np.abs(omega_history))
    final_angle = np.degrees(theta_history[-1])
    ax4.text(0.02, 0.98, f'最大角速度: {max_omega:.3f} rad/s\n最终角度: {final_angle:.1f}°',
             transform=ax4.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    plt.tight_layout()
    
    # 添加调试信息
    print("正在显示图像...")
    print("如果图像没有显示，请检查matplotlib后端设置")
    
    # 显示图像
    plt.show()

def create_3d_parameter_analysis(drawer_system, target_distance=0.5, b_range=(0.1, 2.0), c_range=(0.1, 2.0), grid_size=20):
    """
    创建两个等高线图：
    1. b和c参数与拉出时间的关系
    2. b和c参数与做功的关系
    
    Args:
        drawer_system: 抽屉动力学系统对象
        target_distance: 目标拉出距离 (m)
        b_range: b参数范围 (tuple)
        c_range: c参数范围 (tuple)
        grid_size: 网格大小
    """
    from mpl_toolkits.mplot3d import Axes3D
    import matplotlib.pyplot as plt
    from matplotlib import cm
    import sys
    import time
    
    print(f"开始参数扫描分析，目标距离: {target_distance*100:.1f} cm")
    print(f"b参数范围: {b_range}, c参数范围: {c_range}")
    print(f"网格大小: {grid_size}x{grid_size}")
    
    # 创建参数网格
    b_values = np.linspace(b_range[0], b_range[1], grid_size)
    c_values = np.linspace(c_range[0], c_range[1], grid_size)
    B, C = np.meshgrid(b_values, c_values)
    
    # 存储结果的数组
    time_to_reach = np.zeros((grid_size, grid_size))
    work_done = np.zeros((grid_size, grid_size))  # 新增：存储做功数据
    
    # 修改applied_force函数以使用b和c参数
    original_applied_force = drawer_system.applied_force
    
    def modified_applied_force(self, t, deg=0, b=1.0, c=0.5):
        """修改后的applied_force函数，包含b和c参数"""
        deg_rad = np.radians(deg)
        force_magnitude = b * t + c
        return [force_magnitude * np.cos(deg_rad), force_magnitude * np.sin(deg_rad)]
    
    # 遍历参数组合
    total_combinations = grid_size * grid_size
    completed = 0
    start_time = time.time()
    
    print("开始计算...")
    print("进度条: [" + " " * 50 + "] 0.0%", end="", flush=True)
    
    for i in range(grid_size):
        for j in range(grid_size):
            b_val = B[i, j]
            c_val = C[i, j]
            
            try:
                # 临时修改applied_force函数
                def temp_applied_force(t, deg=0):
                    deg_rad = np.radians(deg)
                    force_magnitude = b_val * t + c_val
                    return [force_magnitude * np.cos(deg_rad), force_magnitude * np.sin(deg_rad)]
                
                drawer_system.applied_force = temp_applied_force
                
                # 运行仿真
                initial_conditions = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                simulation_result = drawer_system.simulate(
                    t_span=(0, 10),
                    initial_conditions=initial_conditions,
                    dt=0.01
                )
                
                # 提取仿真数据
                x_history = simulation_result.y[0, :]
                vx_history = simulation_result.y[3, :]
                vy_history = simulation_result.y[4, :]
                time_points = simulation_result.t
                
                # 找到达到目标距离的时间
                target_indices = np.where(x_history >= target_distance)[0]
                
                if len(target_indices) > 0:
                    reach_idx = target_indices[0]
                    time_to_reach[i, j] = time_points[reach_idx]
                    
                    # 计算做功（到达目标距离为止）
                    time_slice = time_points[:reach_idx+1]
                    vx_slice = vx_history[:reach_idx+1]
                    vy_slice = vy_history[:reach_idx+1]
                    
                    # 计算瞬时功率 P = F·v
                    power_history = []
                    for k, t in enumerate(time_slice):
                        F = temp_applied_force(t)
                        power = F[0] * vx_slice[k] + F[1] * vy_slice[k]
                        power_history.append(max(0, power))  # 只计算正功率
                    
                    # 计算总功 W = ∫P dt
                    if len(power_history) > 1:
                        from scipy.integrate import cumulative_trapezoid
                        total_work = cumulative_trapezoid(power_history, time_slice, initial=0)[-1]
                        work_done[i, j] = abs(total_work)
                    else:
                        work_done[i, j] = 0
                        
                else:
                    # 如果在仿真时间内没有达到目标距离，设为最大时间
                    time_to_reach[i, j] = time_points[-1]
                    work_done[i, j] = np.nan  # 未达到目标距离，做功设为NaN
                    
            except Exception as e:
                print(f"\n参数组合 b={b_val:.2f}, c={c_val:.2f} 仿真失败: {e}")
                time_to_reach[i, j] = np.nan
                work_done[i, j] = np.nan
            
            completed += 1
            progress = (completed / total_combinations) * 100
            
            # 更新进度条
            filled_length = int(50 * completed // total_combinations)
            bar = "█" * filled_length + "-" * (50 - filled_length)
            
            # 计算剩余时间
            elapsed_time = time.time() - start_time
            if completed > 0:
                estimated_total_time = elapsed_time * total_combinations / completed
                remaining_time = estimated_total_time - elapsed_time
                remaining_minutes = int(remaining_time // 60)
                remaining_seconds = int(remaining_time % 60)
                time_str = f" 剩余时间: {remaining_minutes:02d}:{remaining_seconds:02d}"
            else:
                time_str = ""
            
            # 清除当前行并打印新的进度条
            print(f"\r进度条: [{bar}] {progress:.1f}%{time_str}", end="", flush=True)
    
    print("\n计算完成！")
    
    # 恢复原始的applied_force函数
    drawer_system.applied_force = original_applied_force
    
    # 创建两个等高线图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # 第一个等高线图：时间
    contour1 = ax1.contour(B, C, time_to_reach, levels=15)
    ax1.clabel(contour1, inline=True, fontsize=8)
    contourf1 = ax1.contourf(B, C, time_to_reach, levels=50, cmap=cm.viridis, alpha=0.6)
    ax1.set_xlabel('参数 b')
    ax1.set_ylabel('参数 c')
    ax1.set_title(f'等高线图 - 拉出{target_distance*100:.1f}cm所需时间 (秒)')
    fig.colorbar(contourf1, ax=ax1, label='时间 (s)')
    
    # 第二个等高线图：做功
    # 过滤掉无效值
    work_done_filtered = np.where(np.isnan(work_done), np.nanmax(work_done), work_done)
    
    contour2 = ax2.contour(B, C, work_done_filtered, levels=15)
    ax2.clabel(contour2, inline=True, fontsize=8)
    contourf2 = ax2.contourf(B, C, work_done_filtered, levels=50, cmap=cm.plasma, alpha=0.6)
    ax2.set_xlabel('参数 b')
    ax2.set_ylabel('参数 c')
    ax2.set_title(f'等高线图 - 拉出{target_distance*100:.1f}cm所做的功 (焦耳)')
    fig.colorbar(contourf2, ax=ax2, label='功 (J)')
    
    plt.tight_layout()
    plt.show()
    
    # 统计分析
    print("\n=== 参数分析统计结果 ===")
    
    # 时间分析
    valid_times = time_to_reach[~np.isnan(time_to_reach)]
    if len(valid_times) > 0:
        print("--- 时间分析 ---")
        print(f"最短拉出时间: {np.min(valid_times):.3f} 秒")
        print(f"最长拉出时间: {np.max(valid_times):.3f} 秒")
        print(f"平均拉出时间: {np.mean(valid_times):.3f} 秒")
        
        # 找到时间最优参数组合
        min_time_idx = np.unravel_index(np.nanargmin(time_to_reach), time_to_reach.shape)
        optimal_time_b = B[min_time_idx]
        optimal_time_c = C[min_time_idx]
        optimal_time = time_to_reach[min_time_idx]
        
        print(f"时间最优参数组合: b={optimal_time_b:.3f}, c={optimal_time_c:.3f}")
        print(f"对应的拉出时间: {optimal_time:.3f} 秒")
    else:
        print("没有有效的时间仿真结果")
    
    # 做功分析
    valid_work = work_done[~np.isnan(work_done)]
    if len(valid_work) > 0:
        print("\n--- 做功分析 ---")
        print(f"最小做功: {np.min(valid_work):.3f} 焦耳")
        print(f"最大做功: {np.max(valid_work):.3f} 焦耳")
        print(f"平均做功: {np.mean(valid_work):.3f} 焦耳")
        
        # 找到做功最优参数组合
        min_work_idx = np.unravel_index(np.nanargmin(work_done), work_done.shape)
        optimal_work_b = B[min_work_idx]
        optimal_work_c = C[min_work_idx]
        optimal_work = work_done[min_work_idx]
        
        print(f"做功最优参数组合: b={optimal_work_b:.3f}, c={optimal_work_c:.3f}")
        print(f"对应的做功: {optimal_work:.3f} 焦耳")
        
        # 比较时间最优和做功最优
        if len(valid_times) > 0:
            print("\n--- 最优解比较 ---")
            time_optimal_work = work_done[min_time_idx] if not np.isnan(work_done[min_time_idx]) else "N/A"
            work_optimal_time = time_to_reach[min_work_idx] if not np.isnan(time_to_reach[min_work_idx]) else "N/A"
            
            print(f"时间最优解的做功: {time_optimal_work}")
            print(f"做功最优解的时间: {work_optimal_time}")
            
            # 计算效率指标
            if isinstance(time_optimal_work, (int, float)) and isinstance(work_optimal_time, (int, float)):
                time_efficiency = optimal_time / work_optimal_time if work_optimal_time > 0 else float('inf')
                work_efficiency = optimal_work / time_optimal_work if time_optimal_work > 0 else float('inf')
                
                print(f"时间效率比 (时间最优/做功最优时间): {time_efficiency:.3f}")
                print(f"做功效率比 (做功最优/时间最优做功): {work_efficiency:.3f}")
    else:
        print("没有有效的做功仿真结果")
    
    # 相关性分析
    if len(valid_times) > 0 and len(valid_work) > 0:
        # 找到同时有效的数据点
        valid_mask = ~(np.isnan(time_to_reach) | np.isnan(work_done))
        if np.sum(valid_mask) > 1:
            valid_time_flat = time_to_reach[valid_mask]
            valid_work_flat = work_done[valid_mask]
            
            # 计算相关系数
            correlation = np.corrcoef(valid_time_flat, valid_work_flat)[0, 1]
            print(f"\n--- 时间与做功相关性分析 ---")
            print(f"时间与做功的相关系数: {correlation:.3f}")
            
            if correlation > 0.7:
                print("时间与做功呈强正相关")
            elif correlation > 0.3:
                print("时间与做功呈中等正相关")
            elif correlation > -0.3:
                print("时间与做功相关性较弱")
            elif correlation > -0.7:
                print("时间与做功呈中等负相关")
            else:
                print("时间与做功呈强负相关")
    
    return B, C, time_to_reach, work_done
    
    # 打印详细统计信息
    print("\n=== 物理量统计分析 ===")
    print(f"仿真时间: {time_points[-1]:.2f} 秒")
    print(f"最大拉出距离: {max_distance:.1f} cm")
    print(f"最大质心速度: {max_speed:.3f} m/s")
    print(f"总做功: {final_work:.3f} J")
    print(f"最大功率: {max_power:.3f} W")
    print(f"最大角速度: {max_omega:.3f} rad/s")
    print(f"最终旋转角度: {final_angle:.1f}°")
    
    # 计算特定距离的到达时间
    print("\n=== 拉出距离时间分析 ===")
    for dist in [10, 20, 30, 40, 50]:  # cm
        if np.max(x_history * 100) >= dist:
            idx = np.where(x_history * 100 >= dist)[0]
            if len(idx) > 0:
                time_to_reach = time_points[idx[0]]
                print(f"拉出 {dist} cm 用时: {time_to_reach:.3f} 秒")