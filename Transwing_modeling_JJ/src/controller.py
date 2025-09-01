import numpy as np
from math import sin,cos
from simulation import Control_Allocation_Matrix,Control_Allocation_Matrix_F
class PIDController:
    def __init__(self, Kp, Ki, Kd, setpoint, integral_limit=None):
        """
        初始化PID控制器（速度控制）

        :param Kp: 比例增益
        :param Ki: 积分增益
        :param Kd: 微分增益
        :param setpoint: 期望速度（目标垂直速度）
        :param integral_limit: 积分项的限制范围，防止积分过大，格式为 (min_value, max_value)，如果不限制，可以设为 None
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.integral = 0
        self.prev_error = 0
        self.integral_limit = integral_limit  # 积分项限制范围，None表示不限制

    def update(self, current_velocity, dt):
        """
        更新PID控制器

        :param current_velocity: 当前速度
        :param dt: 时间步长
        :return: 控制输出（调整的升力或推力）
        """
        # 计算误差
        error = self.setpoint - current_velocity
        # 积分项
        self.integral += error * dt
        
        # 积分限制，限制积分项的范围
        if self.integral_limit is not None:
            self.integral = np.clip(self.integral, self.integral_limit[0], self.integral_limit[1])

        # 微分项
        derivative = (error - self.prev_error) / dt if dt > 0 else 0
        
        # 控制输出
        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        
        # 更新上一误差值
        self.prev_error = error
        
        return output
    
def init_controllers():
    """
    初始化所有PID控制器，并返回一个字典存储它们。
    """
    controllers = {
        "height_pid": PIDController(Kp=0.4, Ki=0.0, Kd=0.0, setpoint=-180, integral_limit=(-40, 40)),
        "velocity_pid": PIDController(Kp=-0.3, Ki=-0.0, Kd=0.0, setpoint=0.0, integral_limit=(-30, 30)),
        "fixed_vx_pid": PIDController(Kp=0.4, Ki=0.1, Kd=-0.00, setpoint=30, integral_limit=(-10, 10)),
        "fixed_vy_pid": PIDController(Kp=0.03, Ki=0.0, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10)),
        "fixed_phi_pid": PIDController(Kp=2.5, Ki=1, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10)),
        "fixed_theta_pid": PIDController(Kp=0.5, Ki=0.1, Kd=0.0, setpoint=0.0, integral_limit=(-20, 20)),
        "fixed_psi_pid": PIDController(Kp=1, Ki=0.5, Kd=0.0, setpoint=0.0, integral_limit=(-20, 20)),
        "fixed_p_pid": PIDController(Kp=0.1, Ki=0.15, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10)),
        "fixed_q_pid": PIDController(Kp=-0.32, Ki=-0.04, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10)),
        "fixed_r_pid": PIDController(Kp=-0.25, Ki=-0.12, Kd=0., setpoint=0.0, integral_limit=(-20, 20)),
        
        "x_pid": PIDController(Kp=0.2, Ki=0.0, Kd=0.0, setpoint=0.0, integral_limit=(-8, 8)),
        "y_pid": PIDController(Kp=0.2, Ki=0.0, Kd=0.0, setpoint=0.0, integral_limit=(-8, 8)),
        "z_pid": PIDController(Kp=0.5, Ki=0.01, Kd=0.0, setpoint=0.0, integral_limit=(-8, 8)),
        "vx_pid": PIDController(Kp=-0.04, Ki=-0.0, Kd=-0.00, setpoint=0.0, integral_limit=(-4, 4)),
        "vy_pid": PIDController(Kp=0.03, Ki=0.0, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10)),
        "vz_pid": PIDController(Kp=10, Ki=1, Kd=0.0, setpoint=0.0, integral_limit=(-20, 20)),

        "phi_pid": PIDController(Kp=0.8, Ki=0.15, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10)),
        "theta_pid": PIDController(Kp=1.5, Ki=0.15, Kd=0., setpoint=0.0, integral_limit=(-10, 10)),
        "psi_pid": PIDController(Kp=1, Ki=0, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10)),

        "p_pid": PIDController(Kp=-3, Ki=-0.1, Kd=0.0, setpoint=0.0, integral_limit=(-5, 5)),
        "q_pid": PIDController(Kp=10, Ki=1.0, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10)),
        "r_pid": PIDController(Kp=-0.8, Ki=-0, Kd=0.0, setpoint=0.0, integral_limit=(-10, 10))
    }
    return controllers


def MC_update_attitude(t_current, state, dt, controllers,Tilt_progress):
    """
    根据当前时间和状态更新旋翼部分的控制器，并返回分配后的rpm以及当前控制量。

    控制逻辑分段：t in [0,25) 与 t in [25,50)
    """
    # 设置目标值，根据时间段调整
    if 0 <= t_current < 25:
        controllers["x_pid"].setpoint = 10
        controllers["y_pid"].setpoint = 10
    elif 25 <= t_current < 50:
        controllers["x_pid"].setpoint = 0
        controllers["y_pid"].setpoint = 0

    # 固定z和psi目标值均保持不变
    controllers["z_pid"].setpoint = -170
    controllers["psi_pid"].setpoint = 0

    # 生成内环目标：首先更新位置误差产生的速度setpoint
    controllers["vx_pid"].setpoint = controllers["x_pid"].update(state[0], dt)#*0+10
    controllers["vy_pid"].setpoint = controllers["y_pid"].update(state[1], dt)#*0
    controllers["vz_pid"].setpoint = controllers["z_pid"].update(state[2], dt)

    # 航向角rho（此处用psi）以及旋转矩阵（偏航角相关）
    psi = state[8]
    R = np.array([
            [cos(psi), sin(psi), 0],
            [-sin(psi), cos(psi), 0],
            [0, 0, 1]
        ])

    # 由速度控制器更新内环目标，更新对应的姿态角目标
    controllers["theta_pid"].setpoint = controllers["vx_pid"].update(state[3], dt)
    controllers["phi_pid"].setpoint = controllers["vy_pid"].update(state[4], dt)

    # 用旋转矩阵将速度反馈转换到机体系
    feedback = np.array([
        controllers["vx_pid"].update(state[3], dt),
        controllers["vy_pid"].update(state[4], dt),
        controllers["vz_pid"].update(state[5], dt)
    ])
    transformed = R @ feedback
    controllers["theta_pid"].setpoint, controllers["phi_pid"].setpoint, thrust_cmd = transformed

    # 调整推力（减去重力补偿）
    thrust_cmd -= 9.8 * 11

    # 外环（姿态角速率部分）
    controllers["p_pid"].setpoint = controllers["phi_pid"].update(state[6], dt)
    controllers["q_pid"].setpoint = controllers["theta_pid"].update(state[7], dt)
    controllers["r_pid"].setpoint = controllers["psi_pid"].update(state[8], dt)

    M = np.array([
        controllers["p_pid"].update(state[9], dt),
        controllers["q_pid"].update(state[10], dt),
        controllers["r_pid"].update(state[11], dt)
    ])

    rpm = Control_Allocation_Matrix_F(thrust_cmd, M[0], M[1], M[2],Tilt_progress)
    return thrust_cmd, M, rpm


def FW_update_attitude(t_current, state, dt, controllers,Tilt_progress):
    """
    在指定时间段内，计算高度环控制器对速度的期望输出。
    """
    if 0 <= t_current < 100:
        current_height = state[2]
        current_vertical_velocity = state[5]
        # 外环高度控制器更新：生成速度指令
        controllers["velocity_pid"].setpoint = controllers["height_pid"].update(current_height, dt)
        controllers["fixed_vx_pid"].setpoint = 30
        n=controllers["fixed_vx_pid"].update(state[3], dt)
        #print(n)
        n = max(0.3, min(n, 1))
        rpm=12000*n*np.array([1, 1, 1, 1])
        controllers["fixed_phi_pid"].setpoint = 0
        controllers["fixed_theta_pid"].setpoint = controllers["velocity_pid"].update(current_vertical_velocity, dt)
        controllers["fixed_psi_pid"].setpoint = 0.1
        controllers["fixed_p_pid"].setpoint = controllers["fixed_phi_pid"].update(state[6], dt)
        controllers["fixed_q_pid"].setpoint = controllers["fixed_theta_pid"].update(state[7], dt)
        controllers["fixed_r_pid"].setpoint = controllers["fixed_psi_pid"].update(state[8], dt)
        delta_x=controllers["fixed_p_pid"].update(state[9], dt)
        delta_y=controllers["fixed_r_pid"].update(state[11], dt)
        delta_z = controllers["fixed_q_pid"].update(state[10], dt)
    else:
        delta_z = 0
        delta_x = 0
        delta_y = 0
    return delta_z,delta_x,delta_y*10,rpm

def vtol_update_attitufe(t_current, state, dt, controllers,Tilt_progress):

    # 固定z和psi目标值均保持不变
    controllers["z_pid"].setpoint = -170
    controllers["psi_pid"].setpoint = 0

    # 生成内环目标：首先更新位置误差产生的速度setpoint
    controllers["vx_pid"].setpoint = controllers["x_pid"].update(state[0], dt)*0
    controllers["vy_pid"].setpoint = controllers["y_pid"].update(state[1], dt)*0
    controllers["vz_pid"].setpoint = controllers["z_pid"].update(state[2], dt)

    # 航向角rho（此处用psi）以及旋转矩阵（偏航角相关）
    psi = state[8]
    R = np.array([
            [cos(psi), sin(psi), 0],
            [-sin(psi), cos(psi), 0],
            [0, 0, 1]
        ])

    # 由速度控制器更新内环目标，更新对应的姿态角目标
    controllers["theta_pid"].setpoint = controllers["vx_pid"].update(state[3], dt)*0
    controllers["phi_pid"].setpoint = controllers["vy_pid"].update(state[4], dt)*0

    # 用旋转矩阵将速度反馈转换到机体系
    feedback = np.array([
        controllers["vx_pid"].update(state[3], dt),
        controllers["vy_pid"].update(state[4], dt),
        controllers["vz_pid"].update(state[5], dt)
    ])
    transformed = R @ feedback
    controllers["theta_pid"].setpoint, controllers["phi_pid"].setpoint, thrust_cmd = transformed
    controllers["theta_pid"].setpoint=0
    controllers["phi_pid"].setpoint=0
    # 调整推力（减去重力补偿）
    thrust_cmd -= 9.8 * 11

    # 外环（姿态角速率部分）
    controllers["p_pid"].setpoint = controllers["phi_pid"].update(state[6], dt)
    controllers["q_pid"].setpoint = controllers["theta_pid"].update(state[7], dt)
    controllers["r_pid"].setpoint = controllers["psi_pid"].update(state[8], dt)

    M = np.array([
        controllers["p_pid"].update(state[9], dt),
        controllers["q_pid"].update(state[10], dt),
        controllers["r_pid"].update(state[11], dt)
    ])

    rpm = Control_Allocation_Matrix_F(thrust_cmd, M[0], M[1], M[2],Tilt_progress)  
    
    
    # 根据 t_current 判断使用哪种控制策
    if t_current < (3.2*0+10):
        # 前3.2秒：全由 rpm 控制，delta 控制置零
        final_rpm = rpm
        final_delta_z = 0
        final_delta_x = 0
        final_delta_y = 0
    elif  3.2*0+10<=  t_current < 8.0+10:
        # 后4.8秒：rpm 控制线性下降，从 1 到 0
        scale = 1 - (t_current - 3.2*0-10) / 8  # t_current=3.2时scale=1，t_current=8.0时scale=0
        delta_z,delta_x,delta_y,FW_rpm=FW_update_attitude(t_current, state, dt, controllers,Tilt_progress)
        final_rpm = rpm * scale+FW_rpm*(1-scale)

        # 同时 delta 控制全功率生效
        final_delta_z = delta_z*0.7
        final_delta_x = delta_x
        final_delta_y = delta_y 
    else:
        # 超过8.0秒后：rpm 控制完全失效，delta 控制全权接管
        delta_z,delta_x,delta_y,FW_rpm=FW_update_attitude(t_current, state, dt, controllers,Tilt_progress)
        final_rpm=FW_rpm
        final_delta_z = delta_z
        final_delta_x = delta_x
        final_delta_y = delta_y 
    #print(final_rpm,final_delta_z, final_delta_x, final_delta_y)
    return final_delta_z, final_delta_x, final_delta_y, final_rpm