import os
import sys
import numpy as np
import pandas as pd
from math import sin, cos

# 导入待整理文件中的模块
current_dir = os.path.dirname(os.path.abspath(__file__))
module_path = os.path.join(current_dir, "src")
if module_path not in sys.path:
    sys.path.insert(0, module_path)
from src.simulation import simulation, plot_simulation_results_clean, calculate_tilt_progress, Control_Allocation_Matrix
from src.controller import PIDController, init_controllers, MC_update_attitude, vtol_update_attitufe, FW_update_attitude


def main():
    # 超参数：mode==6 全维仿真；mode==3 仅纵平面运动
    mode = 6  # 修改为3即可只保留纵平面运动
    # 仿真参数
    dt = 0.004
    T = 25
    t = np.arange(0, T, dt)
    n = len(t)
    initial_state = [0, 0, -170, 30, 0, 0, 0, 0, 0, 0, 0, 0]
    state = np.zeros((n, 12))
    state[0, :] = initial_state

    # 初始化各类setpoints存储数组
    height_setpoints = np.zeros(n)
    height_setpoints[n-1] = -170
    velocity_setpoints = np.zeros(n)
    x_setpoints = np.zeros(n)
    y_setpoints = np.zeros(n)
    vx_setpoints = np.zeros(n)
    vy_setpoints = np.zeros(n)
    phi_setpoints = np.zeros(n)
    theta_setpoints = np.zeros(n)
    psi_setpoints = np.zeros(n)
    rate_phi_setpoints = np.zeros(n)
    rate_theta_setpoints = np.zeros(n)
    rate_psi_setpoints = np.zeros(n)
    delta_z_values = np.zeros(n)
    delta_x_values = np.zeros(n)
    delta_y_values = np.zeros(n)
    delta_x=0
    delta_y=0
    delta_z=0
    # 控制器初始化
    controllers = init_controllers()
    Tilt_progress = 0.0
    # 初始rpm
    rpm = np.array([7500.0, 7500.0, 7500.0, 7500.0])
    
    # 创建一个空列表，用来存储每个时间点的数据
    data_to_save = []

    # 仿真主循环
    for i in range(n - 1):
        t_current = t[i]
        
        '''# 更新旋翼控制器（只在t<30内生效）
        if 0 <= t_current < 30:
            thrust_cmd, M, rpm = MC_update_attitude(t_current, state[i, :], dt, controllers, Tilt_progress)
            height_setpoints[i] = controllers["z_pid"].setpoint
            velocity_setpoints[i] = controllers["vz_pid"].setpoint
            x_setpoints[i] = controllers["x_pid"].setpoint
            y_setpoints[i] = controllers["y_pid"].setpoint
            vx_setpoints[i] = controllers["vx_pid"].setpoint
            vy_setpoints[i] = controllers["vy_pid"].setpoint
            phi_setpoints[i] = controllers["phi_pid"].setpoint
            theta_setpoints[i] = controllers["theta_pid"].setpoint
            psi_setpoints[i] = controllers["psi_pid"].setpoint
            rate_phi_setpoints[i] = controllers["p_pid"].setpoint
            rate_theta_setpoints[i] = controllers["q_pid"].setpoint
            rate_psi_setpoints[i] = controllers["r_pid"].setpoint
        if t_current >= 10 and t_current < 18:
            scale = 1 - (t_current - 3.2*0-10) / 8
            delta_z, delta_x, delta_y, rpm = vtol_update_attitufe(t_current, state[i, :], dt, controllers, Tilt_progress)
            height_setpoints[i] = controllers["height_pid"].setpoint
            velocity_setpoints[i] = controllers["velocity_pid"].setpoint
            x_setpoints[i] = controllers["x_pid"].setpoint
            y_setpoints[i] = controllers["y_pid"].setpoint
            vx_setpoints[i] = controllers["fixed_vx_pid"].setpoint
            vy_setpoints[i] = controllers["vy_pid"].setpoint
            phi_setpoints[i] = controllers["fixed_phi_pid"].setpoint
            theta_setpoints[i] = controllers["fixed_theta_pid"].setpoint
            psi_setpoints[i] = controllers["fixed_psi_pid"].setpoint
            rate_phi_setpoints[i] = controllers["fixed_p_pid"].setpoint
            rate_theta_setpoints[i] = controllers["fixed_q_pid"].setpoint*(1-scale)*0.7
            rate_psi_setpoints[i] = controllers["fixed_r_pid"].setpoint'''
        if t_current >= 0:
            # 更新高度控制：delta_z 用于高度控制补偿
            delta_z, delta_x, delta_y, rpm = FW_update_attitude(t_current, state[i, :], dt, controllers, Tilt_progress)
            height_setpoints[i] = controllers["height_pid"].setpoint
            velocity_setpoints[i] = controllers["velocity_pid"].setpoint
            x_setpoints[i] = controllers["x_pid"].setpoint
            y_setpoints[i] = controllers["y_pid"].setpoint
            vx_setpoints[i] = controllers["fixed_vx_pid"].setpoint
            vy_setpoints[i] = controllers["vy_pid"].setpoint
            phi_setpoints[i] = controllers["fixed_phi_pid"].setpoint
            theta_setpoints[i] = controllers["fixed_theta_pid"].setpoint
            psi_setpoints[i] = controllers["fixed_psi_pid"].setpoint
            rate_phi_setpoints[i] = controllers["fixed_p_pid"].setpoint
            rate_theta_setpoints[i] = controllers["fixed_q_pid"].setpoint
            rate_psi_setpoints[i] = controllers["fixed_r_pid"].setpoint

        # 记录setpoints信息，便于后续绘图分析
        delta_z_values[i] = delta_z
        delta_x_values[i] = delta_x
        delta_y_values[i] = delta_y

        # 计算倾斜进度（可用于仿真内的参数调整）
        Tilt_progress = calculate_tilt_progress(t_current, 10)*0+100
        print(rpm)
        # 更新下一个状态，simulation 函数返回下一个状态向量
        state_next = simulation(
            dt,
            state[i, :],
            delta_z,
            delta_x,
            delta_y,
            rpm,
            Tilt_progress
        )

        # 如果仅保留纵平面运动，则强制将横向相关状态置零：
        if mode == 3:
            state_next[1] = 0     # y 位置
            state_next[4] = 0     # y 速度
            state_next[6] = 0     # 横滚角 phi
            state_next[8] = 0     # 偏航角 psi
            state_next[9] = 0     # 横滚角速率 p
            state_next[11] = 0    # 偏航角速率 r

        state[i + 1, :] = state_next

        # 将当前时间和状态添加到 data_to_save 列表中
        data_to_save.append([t_current] + state[i + 1, :].tolist())

    # 将 data_to_save 转换为 pandas DataFrame
    df = pd.DataFrame(data_to_save, columns=['t', 'x', 'y', 'z', 'roll', 'pitch', 'yaw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'])

    # 保存为 CSV 文件
    df.to_csv('data.csv', index=False)

    # 仿真结束后绘制结果
    plot_simulation_results_clean(
        t, state, height_setpoints, velocity_setpoints, delta_z_values, delta_x_values, delta_y_values,
        x_setpoints, y_setpoints, vx_setpoints, vy_setpoints,
        phi_setpoints, theta_setpoints, psi_setpoints,
        rate_phi_setpoints, rate_theta_setpoints, rate_psi_setpoints
    )


if __name__ == '__main__':
    main()
