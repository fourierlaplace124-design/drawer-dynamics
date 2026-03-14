import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 设置后端以支持动画
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import matplotlib.animation as animation
from dataclasses import dataclass
from typing import Tuple, List
from dataclasses import dataclass, field
from numba import jit, njit

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ==================== Numba优化的计算函数 ====================

@njit
def applied_force_numba(t, deg=0.0):
    """施加的外力（x方向）- Numba优化版本"""
    deg_rad = np.radians(deg)
    return np.array([0.5 * np.cos(deg_rad), (0.5 * np.sin(t)) * np.sin(deg_rad)])

@njit
def get_drawer_corners_numba(x, y, theta_z, length, width):
    """获取抽屉四个角的位置（考虑旋转）- Numba优化版本"""
    half_length = length / 2
    half_width = width / 2
    
    # 局部坐标系中的四个角
    local_corners = np.array([
        [-half_length, -half_width],  # 左后角
        [half_length, -half_width],   # 右后角
        [half_length, half_width],    # 右前角
        [-half_length, half_width]    # 左前角
    ])
    
    # 旋转矩阵
    cos_theta = np.cos(theta_z)
    sin_theta = np.sin(theta_z)
    
    # 转换到全局坐标系
    global_corners = np.zeros((4, 2))
    for i in range(4):
        # 旋转
        rotated_x = cos_theta * local_corners[i, 0] - sin_theta * local_corners[i, 1]
        rotated_y = sin_theta * local_corners[i, 0] + cos_theta * local_corners[i, 1]
        # 平移
        global_corners[i, 0] = x + rotated_x
        global_corners[i, 1] = y + rotated_y
    
    return global_corners

@njit
def check_wall_contact_numba(corners, wall_positions):
    """检查抽屉四个角是否分别与左右墙壁接触 - Numba优化版本"""
    corner_contacts = np.zeros(4, dtype=np.bool_)
    
    for i in range(4):
        corner_y = corners[i, 1]
        # 检查该角是否接触左墙或右墙
        contact_left_wall = corner_y <= wall_positions[0]
        contact_right_wall = corner_y >= wall_positions[1]
        # 该角接触任一墙壁即为True
        corner_contacts[i] = contact_left_wall or contact_right_wall
    
    return corner_contacts

@njit
def compute_penetration_numba(corners, wall_positions):
    """计算与墙壁的穿透深度 - Numba优化版本"""
    penetration_left = 0.0
    penetration_right = 0.0
    
    for i in range(4):
        corner_y = corners[i, 1]
        
        # 计算左墙穿透深度
        if corner_y < wall_positions[0]:
            penetration_left = max(penetration_left, wall_positions[0] - corner_y)
        
        # 计算右墙穿透深度
        if corner_y > wall_positions[1]:
            penetration_right = max(penetration_right, corner_y - wall_positions[1])
    
    return penetration_left, penetration_right

@njit
def compute_corner_constraint_forces_numba(x, y, theta_z, x_dot, y_dot, theta_z_dot,
                                         corners, corner_contacts, wall_positions,
                                         contact_stiffness, friction_constant):
    """计算每个角的约束力（墙壁法向力和摩擦力）- Numba优化版本"""
    F_constraint = np.zeros(3)
    
    for i in range(4):
        if corner_contacts[i]:
            corner_x, corner_y = corners[i, 0], corners[i, 1]
            
            # 计算该角的穿透深度
            penetration_left = max(0.0, wall_positions[0] - corner_y) if corner_y <= wall_positions[0] else 0.0
            penetration_right = max(0.0, corner_y - wall_positions[1]) if corner_y >= wall_positions[1] else 0.0
            
            # 法向力（弹簧模型）
            N_left = contact_stiffness * penetration_left if penetration_left > 0 else 0.0
            N_right = contact_stiffness * penetration_right if penetration_right > 0 else 0.0
            
            # 计算该角的速度（考虑旋转）
            r_x = corner_x - x
            r_y = corner_y - y
            
            # 角点的速度 = 质心速度 + 角速度 × 位置向量
            v_corner_x = x_dot - theta_z_dot * r_y
            
            # 该角的摩擦力
            normal_force = N_left + N_right
            
            # 摩擦力方向与速度方向相反
            friction_direction_x = -np.sign(v_corner_x) if abs(v_corner_x) != 0 else 0.0
            
            # 该角的摩擦力
            f_friction_x = friction_constant * normal_force * friction_direction_x
           
            # 累加到总约束力
            # y方向法向力：左墙向右(+)，右墙向左(-)
            F_constraint[1] += N_left - N_right
            
            # x方向摩擦力
            F_constraint[0] += f_friction_x
            
            # 计算力矩：F × r
            # 法向力产生的力矩
            M_normal = (N_left - N_right) * r_x
            # 摩擦力产生的力矩
            M_friction = f_friction_x * r_y
            
            F_constraint[2] += M_normal + M_friction
    
    return F_constraint

@njit
def is_in_static_friction_state_numba(x, y, theta_z, x_dot, y_dot, theta_z_dot,
                                     corners, corner_contacts, wall_positions,
                                     contact_stiffness, friction_constant, F_applied):
    """判断是否处于静摩擦状态 - Numba优化版本"""
    # 检查是否有接触点
    has_contact = False
    for i in range(4):
        if corner_contacts[i]:
            has_contact = True
            break
    
    if not has_contact:
        return False  # 没有接触，不存在摩擦
    
    # 检查速度是否为零（或接近零）
    velocity_magnitude = np.sqrt(x_dot**2 + y_dot**2)
    angular_velocity_magnitude = abs(theta_z_dot)
    
    if velocity_magnitude > 0 or angular_velocity_magnitude > 0:
        return False  # 已经在运动，不是静摩擦状态
    
    # 计算总的法向力
    total_normal_force = 0.0
    
    for i in range(4):
        if corner_contacts[i]:
            corner_y = corners[i, 1]
            
            # 计算该角的穿透深度
            penetration_left = max(0.0, wall_positions[0] - corner_y) if corner_y <= wall_positions[0] else 0.0
            penetration_right = max(0.0, corner_y - wall_positions[1]) if corner_y >= wall_positions[1] else 0.0
            
            # 法向力（弹簧模型）
            N_left = contact_stiffness * penetration_left if penetration_left > 0 else 0.0
            N_right = contact_stiffness * penetration_right if penetration_right > 0 else 0.0
            
            total_normal_force += N_left + N_right
    
    # 最大静摩擦力
    max_static_friction = friction_constant * total_normal_force
    
    # 外力大小
    applied_force_magnitude = np.sqrt(F_applied[0]**2 + F_applied[1]**2)
    
    # 如果外力小于等于最大静摩擦力，则处于静摩擦状态
    return applied_force_magnitude <= max_static_friction

@njit
def system_equations_2d_numba(t, y, length, width, wall_gap, mass, Izz, handle_width,
                             contact_stiffness, friction_constant, F_applied):
    """抽屉动力学（x, y, θz 三自由度）- 完全Numba优化版本"""
    # 确保所有输入都是正确的数值类型
    t = float(t)
    length = float(length)
    width = float(width)
    wall_gap = float(wall_gap)
    mass = float(mass)
    Izz = float(Izz)
    handle_width = float(handle_width)
    contact_stiffness = float(contact_stiffness)
    friction_constant = float(friction_constant)
    
    distance = 2 * wall_gap + width  # 两墙之间的总距离
    wall_positions = np.array([-(width/2 + wall_gap), width/2 + wall_gap])

    n = 3
    q = y[:n]        # [x, y, θz] 位置和转角
    q_dot = y[n:]    # [x_dot, y_dot, θz_dot] 速度和角速度
    
    # 提取状态变量
    x, y_pos, theta_z = q[0], q[1], q[2]
    x_dot, y_dot, theta_z_dot = q_dot[0], q_dot[1], q_dot[2]
    
    # 使用传入的外力（由类方法计算，可以被优化器重写）
    
    # 检查四个角是否与墙壁接触
    corners = get_drawer_corners_numba(x, y_pos, theta_z, length, width)
    corner_contacts = check_wall_contact_numba(corners, wall_positions)
    
    # 计算每个角的约束力
    F_constraint = compute_corner_constraint_forces_numba(
        x, y_pos, theta_z, x_dot, y_dot, theta_z_dot,
        corners, corner_contacts, wall_positions,
        contact_stiffness, friction_constant
    )
    
    # 建立外力向量 [Fx, Fy, Mz]
    F_external = np.zeros(3, dtype=np.float64)
    F_external[0] = F_applied[0] + F_constraint[0]  # x方向力
    F_external[1] = F_applied[1] + F_constraint[1]  # y方向力
    F_external[2] = handle_width * F_applied[0] + length / 2 * F_applied[1] + F_constraint[2]  # z轴力矩

    # 质量矩阵 (3x3) - 保持与原版本完全一致的构建方式
    M = np.zeros((3, 3), dtype=np.float64)
    M[0, 0] = mass
    M[1, 1] = mass
    M[2, 2] = Izz
    
    # 保留原始版本中的角度计算（虽然在当前逻辑中未使用，但保持一致性）
    sin_alpha_1 = distance / np.sqrt(width*width + length*length)
    alpha_1 = np.arcsin(sin_alpha_1)
    cos_alpha_1 = np.cos(alpha_1)

    alpha_2 = np.arctan(length/width)
    sin_alpha_2 = np.sin(alpha_2)
    cos_alpha_2 = np.cos(alpha_2)

    theta_stuck_rad = alpha_1 - alpha_2
    theta_stuck = np.degrees(theta_stuck_rad)
    
    # 静摩擦判断：如果速度为零且外力不足以克服静摩擦，则加速度为零
    if is_in_static_friction_state_numba(x, y_pos, theta_z, x_dot, y_dot, theta_z_dot,
                                        corners, corner_contacts, wall_positions,
                                        contact_stiffness, friction_constant, F_applied):
        q_ddot = np.zeros(3, dtype=np.float64)  # 静摩擦状态，加速度为零
    else:
        # 求解加速度 - 使用与原版本相同的变量名
        total_force = F_external
        q_ddot = np.linalg.solve(M, total_force)
    
    return np.concatenate((q_dot, q_ddot))

# ==================== 结束Numba优化函数 ====================

@dataclass
class DrawerParams:
    """抽屉系统参数"""
    # 几何参数
    length: float          # 抽屉长度 (m) - 沿拉出方向 (x方向)
    width: float           # 抽屉宽度 (m) - 垂直拉出方向 (y方向)
    handle_width: float     # 把手到中心线的距离 (m)
    wall_gap: float # 抽屉边缘到墙的距离

    
    # 物理参数
    mass: float            # 抽屉质量 (kg)
    Izz: float             # 绕z轴转动惯量 (kg·m²)
 
    # --- 对于有默认值的参数，也在这里定义 ---
    height: float = 0.2
    contact_stiffness: float = 1e5  
    friction_constant: float = 0.5

    width_between_handles_and_wall: float = field(init=False)
 
    def __post_init__(self):
        """
        在对象初始化完成后，自动调用此方法来计算衍生属性。
        """
        # 计算把手到墙壁的距离
        # 这里应该使用width（y方向）来计算墙壁间的关系
        self.width_between_handles_and_wall = (self.width + 2 * self.wall_gap) / 2 - self.handle_width

class DrawerDynamics2D:
    """抽屉动力学系统"""
    
    def __init__(self, params: DrawerParams = None):
        """
        初始化抽屉动力学系统
        """
        self.params = params if params is not None else DrawerParams()
        self.wall_gap = self.params.wall_gap
        half_drawer_width = self.params.width / 2
        self.wall_positions = [-half_drawer_width - self.wall_gap, half_drawer_width + self.wall_gap]  # 左右墙壁位置
        
        # 仿真结果存储
        self.solution = None
        self.time_points = None
    
    def applied_force(self, t: float, deg: float = 0) -> np.ndarray:
        """
        施加的外力（x方向）
        持续向正x方向拉抽屉
        外力方向遵循角度制，当拉力水平时，deg = 0
        """
        return applied_force_numba(t, deg)

    def system_equations_2d(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        抽屉动力学（x, y, θz 三自由度）- 完全Numba优化版本
        状态变量: y = [x, y, θz, x_dot, y_dot, θz_dot]
        x: 抽屉抽出距离
        y: 抽屉左右偏移（受墙壁限制）
        θz: 抽屉旋转角度
        """
        # 在类方法中计算外力（这样可以被高斯过程优化器重写）
        F_applied = self.applied_force(t, 0)
        
        # 确保F_applied是连续的numpy数组格式，Numba要求
        if not isinstance(F_applied, np.ndarray):
            F_applied = np.array(F_applied, dtype=np.float64)
        else:
            # 确保是连续数组和正确的数据类型
            F_applied = np.ascontiguousarray(F_applied, dtype=np.float64)
        
        # 确保状态向量也是连续数组
        y = np.ascontiguousarray(y, dtype=np.float64)
        
        # 使用Numba优化的函数进行计算，传入外力
        return system_equations_2d_numba(
            t, y,
            self.params.length, self.params.width, self.params.wall_gap,
            self.params.mass, self.params.Izz, self.params.handle_width,
            self.params.contact_stiffness, self.params.friction_constant,
            F_applied
        )

    def check_wall_contact(self, x, y, theta_z):
        """
        检查抽屉四个角是否分别与左右墙壁接触
        
        Returns:
            corner_contacts: 字典，包含每个角的接触状态
            {
                'left_back': bool,    # 左后角是否接触墙壁
                'right_back': bool,   # 右后角是否接触墙壁
                'right_front': bool,  # 右前角是否接触墙壁
                'left_front': bool    # 左前角是否接触墙壁
            }
        """
        # 使用Numba优化的函数
        corners = get_drawer_corners_numba(x, y, theta_z, self.params.length, self.params.width)
        wall_positions = np.array(self.wall_positions)
        corner_contacts_array = check_wall_contact_numba(corners, wall_positions)
        
        # 转换为字典格式以保持接口兼容性
        corner_names = ['left_back', 'right_back', 'right_front', 'left_front']
        corner_contacts = {}
        for i, name in enumerate(corner_names):
            corner_contacts[name] = corner_contacts_array[i]
        
        return corner_contacts

    def is_in_static_friction_state(self, q, q_dot, corner_contacts, F_applied):
        """
        判断是否处于静摩擦状态
        
        Args:
            q: 位置状态 [x, y, theta_z]
            q_dot: 速度状态 [x_dot, y_dot, theta_z_dot]
            corner_contacts: 四个角的接触状态字典
            F_applied: 施加的外力 [Fx, Fy]
            
        Returns:
            bool: 是否处于静摩擦状态
        """
        x, y, theta_z = q
        x_dot, y_dot, theta_z_dot = q_dot
        
        # 转换字典为数组格式
        corner_names = ['left_back', 'right_back', 'right_front', 'left_front']
        corner_contacts_array = np.array([corner_contacts[name] for name in corner_names], dtype=np.bool_)
        
        # 使用Numba优化的函数
        corners = get_drawer_corners_numba(x, y, theta_z, self.params.length, self.params.width)
        wall_positions = np.array(self.wall_positions)
        
        return is_in_static_friction_state_numba(
            x, y, theta_z, x_dot, y_dot, theta_z_dot,
            corners, corner_contacts_array, wall_positions,
            self.params.contact_stiffness, self.params.friction_constant, F_applied
        )

    def compute_corner_constraint_forces(self, q, q_dot, corner_contacts, F_applied):
        """
        计算每个角的约束力（墙壁法向力和摩擦力）
        
        Args:
            q: 位置状态 [x, y, theta_z]
            q_dot: 速度状态 [x_dot, y_dot, theta_z_dot]
            corner_contacts: 四个角的接触状态字典
            F_applied: 施加的外力
        """
        x, y, theta_z = q
        x_dot, y_dot, theta_z_dot = q_dot
        
        # 转换字典为数组格式
        corner_names = ['left_back', 'right_back', 'right_front', 'left_front']
        corner_contacts_array = np.array([corner_contacts[name] for name in corner_names], dtype=np.bool_)
        
        # 使用Numba优化的函数
        corners = get_drawer_corners_numba(x, y, theta_z, self.params.length, self.params.width)
        wall_positions = np.array(self.wall_positions)
        
        return compute_corner_constraint_forces_numba(
            x, y, theta_z, x_dot, y_dot, theta_z_dot,
            corners, corner_contacts_array, wall_positions,
            self.params.contact_stiffness, self.params.friction_constant
        )
    
    def get_drawer_corners(self, x, y, theta_z):
        """
        获取抽屉四个角的位置（考虑旋转）
        
        Args:
            x, y: 抽屉中心位置
            theta_z: 绕z轴旋转角度
            
        Returns:
            corners: 四个角的坐标列表 [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
        """
        # 使用Numba优化的函数
        corners_array = get_drawer_corners_numba(x, y, theta_z, self.params.length, self.params.width)
        
        # 转换为列表格式以保持接口兼容性
        global_corners = []
        for i in range(4):
            global_corners.append([corners_array[i, 0], corners_array[i, 1]])
        
        return global_corners
    
    def compute_penetration(self, x, y, theta_z):
        """
        计算与墙壁的穿透深度
        
        Args:
            x, y: 抽屉中心位置
            theta_z: 旋转角度
            
        Returns:
            penetration_A, penetration_B: 左右墙壁的穿透深度
        """
        # 使用Numba优化的函数
        corners = get_drawer_corners_numba(x, y, theta_z, self.params.length, self.params.width)
        wall_positions = np.array(self.wall_positions)
        penetration_A, penetration_B = compute_penetration_numba(corners, wall_positions)
        
        return penetration_A, penetration_B
    
    
    
    def simulate(self, t_span=(0, 10), initial_conditions=None, dt=0.001):
        """
        运行仿真
        
        Args:
            t_span: 时间范围 (start, end)
            initial_conditions: 初始条件 [x0, y0, theta0, vx0, vy0, omega0]
            要注意，这里的x,y是抽屉中心的位置
            dt: 时间步长
            
        Returns:
            solution: 仿真结果
        """
        if initial_conditions is None:
            # 默认初始条件：抽屉在原点，给一个小的正x方向初始速度
            initial_conditions = [0, 0, 0, 0.1, 0, 0]  # 给x方向一个小的初始速度
        
        # 时间点
        self.time_points = np.arange(t_span[0], t_span[1], dt)
        
        # 求解微分方程 - 使用Radau隐式方法（龙格库塔45隐式）
        self.solution = solve_ivp(
            self.system_equations_2d,
            t_span,
            initial_conditions,
            t_eval=self.time_points,
            method='Radau',  # 龙格库塔45隐式方法，适合刚性系统
            rtol=1e-6,       # 保持原有精度
            atol=1e-8,       # 保持原有精度
            max_step=dt      # 保持原有步长限制
        )
        
        return self.solution