import os
import math
import logging
from typing import Tuple, Union, Dict, Any
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
import matplotlib.pyplot as plt

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# simulation
def simulation(dt: float, state: np.ndarray, delta_z: float, delta_x: float,delta_y: float, rpm: np.ndarray, Tilt_progress: float) -> np.ndarray:
    """
    Compute the next simulation state given the current state and control inputs.

    Parameters:
        dt (float): Time step [s].
        state (np.ndarray): Current state vector.
        delta_z (float): Control input for delta_z (limited to [-0.26, 0.26]).
        rpm (np.ndarray): Motor speeds in RPM.
        Tilt_progress (float): Tilt progress (0 to 100).

    Returns:
        np.ndarray: Updated state vector.
    """
    rho = 1.225  # Air density [kg/m^3]
    S = 0.45     # Wing area [m^2]
    l = 2.7      # Wingspan [m]
    mass = 11.0  # Mass [kg]
    
    # Set up data paths relative to this file
    data1_path = os.path.join(os.path.dirname(__file__), '../data/based_Longitudinal_data1.csv')
    data2_path = os.path.join(os.path.dirname(__file__), '../data/another_Longitudinal_data1.csv')

    # Read aerodynamic data
    data1 = pd.read_csv(data1_path)
    data2 = pd.read_csv(data2_path)

    # Extract inertial velocity and Euler angles
    vx, vy, vz = state[3], state[4], state[5]
    phi, theta, psi = state[6], state[7], state[8]
    v = np.sqrt(vx**2 + vy**2 + vz**2)

    # Convert inertial velocity to body frame for angle computation
    velocity_body = inertial_to_body(np.array([vx, vy, vz]), phi, theta, psi)
    vb_x, vb_y, vb_z = velocity_body

    # Compute angle of attack (alpha) and sideslip angle (beta)
    alpha = np.arctan2(vb_z, vb_x) if vx != 0 else 0.0
    beta = np.arcsin(vb_y / v) if v != 0 else 0.0

    # Constrain angles and delta_z within defined limits
    alpha = np.clip(alpha, -0.35, 0.35)
    beta = np.clip(beta, -0.26, 0.26)
    delta_z = np.clip(delta_z, -0.26, 0.26)
    result1 = compute_longitudinal_values(Tilt_progress, delta_z*180/np.pi, alpha*180/np.pi)
    result2 = compute_longitudinal_deltavalues(Tilt_progress, alpha*180/np.pi, beta*180/np.pi)
    # Aerodynamic coefficient interpolation
    try:
        t1, data1_t1, t2, data1_t2 = interpolate_tilt_progress(data1, Tilt_progress)
        _, data2_t1, _, data2_t2 = interpolate_tilt_progress(data2, Tilt_progress)

        success1_t1, cl_t1, cd_t1, cmt_t1 = bilinear_interpolate1(data1_t1, delta_z, alpha)
        success1_t2, cl_t2, cd_t2, cmt_t2 = bilinear_interpolate1(data1_t2, delta_z, alpha)
        success2_t1, delta_cl_t1, delta_cd_t1 = bilinear_interpolate2(data2_t1, alpha, beta)
        success2_t2, delta_cl_t2, delta_cd_t2 = bilinear_interpolate2(data2_t2, alpha, beta)

        if success1_t1 and success1_t2 and success2_t1 and success2_t2:
            CL = linear_interpolate(
                Tilt_progress, t1, cl_t1 + delta_cl_t1, t2, cl_t2 + delta_cl_t2
            )
            CD = linear_interpolate(
                Tilt_progress, t1, cd_t1 + delta_cd_t1, t2, cd_t2 + delta_cd_t2
            )
            Cmt = linear_interpolate(Tilt_progress, t1, cmt_t1, t2, cmt_t2)
        else:
            CL, CD, Cmt = 0.0, 0.0, 0.0

    except Exception as e:
        print(f"Error during interpolation: {e}")
        CL, CD, Cmt = 0.0, 0.0, 0.0
    #CL= result1[0]+result2[0]
    #CD= result1[1]+result2[1]
    #print(result1)
    #Cmt= result1[2]
    # Calculate aerodynamic forces in wind frame
    lift_wind = 0.5 * rho * v**2 * S * CL
    drag_wind = 0.5 * rho * v**2 * S * CD
    Cc, Clt, Cnt = compute_total_values(alpha, beta, delta_x, delta_y)
    lateral_wind = 0.5 * rho * v**2 * S * Cc
    roll_wind = 0.5 * rho * v**2 * S * Clt
    yaw_wind = 0.5 * rho * v**2 * S * Cnt
    # Convert wind forces to body frame
    R_bw = wind_to_body(alpha, beta)
    forces_wind = np.array([-drag_wind, lateral_wind, -lift_wind])
    forces_body = R_bw @ forces_wind

    # Zero out forces if tilt progress is zero
    if Tilt_progress == 0:
        forces_body = np.zeros(3)

    # Compute aerodynamic moment (about the y-axis)
    moments = np.array([roll_wind, 0.5 * rho * v**2 * S * l * Cmt, yaw_wind])
    if Tilt_progress == 0:
        moments = np.zeros(3)
    #print(Cmt)
    #print(delta_z*180/np.pi)
    #print(alpha*180/np.pi)
    # Compute propeller thrust and torque contributions
    prop_thrust_realtime, prop_torque, moment_prop = prop_thrust(state, rpm, Tilt_progress)
    moments += prop_torque + moment_prop
    forces_body += prop_thrust_realtime

    # Update inertia based on tilt progress
    inertia = np.zeros(6)
    inertia[0] = -6E-09 * Tilt_progress**4 - 5E-07 * Tilt_progress**3 + 7E-05 * Tilt_progress**2 + 0.0216 * Tilt_progress + 0.8871
    inertia[1] = 6E-09 * Tilt_progress**4 - 2E-07 * Tilt_progress**3 - 6E-05 * Tilt_progress**2 - 0.0006 * Tilt_progress + 0.7254
    inertia[2] = -1.32E-08 * Tilt_progress**4 + 1.6370E-06 * Tilt_progress**3 - 6.7715E-05 * Tilt_progress**2 + 0.0192765275 * Tilt_progress + 1.4931783160
    inertia[3] = (3.942E-09 * Tilt_progress**4 + 6.0911E-08 * Tilt_progress**3 - 9.585E-05 * Tilt_progress**2 + 0.00523 * Tilt_progress + 0.0235) * 0
    '''
    try:
        # 计算当前状态的导数
        k1 = dynamics(state, forces_body, moments, mass, inertia)
        # 用前向欧拉法更新状态
        state = state + dt * k1

        # 归一化欧拉角到 [-pi, pi)
        state[6] = (state[6] + np.pi) % (2 * np.pi) - np.pi
        state[7] = (state[7] + np.pi) % (2 * np.pi) - np.pi
        state[8] = (state[8] + np.pi) % (2 * np.pi) - np.pi

    except Exception as ex:
        print(f"Error during dynamics calculation: {ex}")
    '''
    # Update state using Runge-Kutta 4th order integration
    try:
        k1 = dynamics(state, forces_body, moments, mass, inertia)
        k2 = dynamics(state + dt / 2 * k1, forces_body, moments, mass, inertia)
        k3 = dynamics(state + dt / 2 * k2, forces_body, moments, mass, inertia)
        k4 = dynamics(state + dt * k3, forces_body, moments, mass, inertia)

        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        # Normalize Euler angles to [-pi, pi)
        state[6] = (state[6] + np.pi) % (2 * np.pi) - np.pi
        state[7] = (state[7] + np.pi) % (2 * np.pi) - np.pi
        state[8] = (state[8] + np.pi) % (2 * np.pi) - np.pi

    except Exception as ex:
        print(f"Error during dynamics calculation: {ex}")

    return state


# dynamics
def dynamics(state, forces, moments, mass, inertia, g=9.81):
    """
    Calculate the derivative of the state based on current forces, moments, and inertia.

    :param state: Current state [x, y, z, vx, vy, vz, phi, theta, psi, p, q, r]
    :param forces: External forces [Fx, Fy, Fz] (in body frame)
    :param moments: External moments [Mx, My, Mz] (in body frame)
    :param mass: Mass of the body
    :param inertia: Inertia tensor [Ixx, Iyy, Izz]
    :param g: Gravity constant (default: 9.81 m/s^2)
    :return: Derivative of the state
    """
    x, y, z, vx, vy, vz, phi, theta, psi, p, q, r = state
    Fx, Fy, Fz = forces
    Mx, My, Mz = moments
    Ixx, Iyy, Izz, Ixz, Iyz, Ixy = inertia

    # Transform forces to inertial frame
    forces_inertial = body_to_inertial(np.array([Fx, Fy, Fz]), phi, theta, psi)

    # Linear acceleration in inertial frame (gravity acts along +z)
    accel = forces_inertial / mass + np.array([0, 0, g])

    # Angular acceleration
    omega = np.array([p, q, r])
    I = np.array([
        [Ixx, Ixy, Ixz],
        [Ixy, Iyy, Iyz],
        [Ixz, Iyz, Izz]
    ])
    omega_cross = np.cross(omega, np.dot(I, omega))
    omega_dot = np.linalg.inv(I).dot(np.array([Mx, My, Mz]) - omega_cross)
    # Euler angles derivatives
    phi_dot = p + (q * np.sin(phi) + r * np.cos(phi)) * np.tan(theta)
    theta_dot = q * np.cos(phi) - r * np.sin(phi)
    psi_dot = (q * np.sin(phi) + r * np.cos(phi)) / np.cos(theta)

    return np.array([vx, vy, vz, *accel, phi_dot, theta_dot, psi_dot, *omega_dot])

def prop_thrust(
    state: np.ndarray, rpm: np.ndarray, Tilt_progress: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes propeller thrust, torque, and moment based on the current state.
    """
    j = np.zeros(4)
    ct = np.zeros(4)
    cq = np.zeros(4)
    vx, vy, vz = state[3], state[4], state[5]
    phi, theta, psi = state[6], state[7], state[8]
    v = np.linalg.norm([vx, vy, vz])
    velocity_body = inertial_to_body(np.array([vx, vy, vz]), phi, theta, psi)

    thrust_direction_r = prop_thrust_direction_right(Tilt_progress)
    if Tilt_progress == 0:
        thrust_direction_r = np.array([[0, -1, 0],
                                       [0, 0, 1],
                                       [-1, 0, 0]])
    thrust_direction_l = prop_thrust_direction_left(Tilt_progress)
    if Tilt_progress == 0:
        thrust_direction_l = np.array([[0, 1, 0],
                                       [0, 0, -1],
                                       [-1, 0, 0]])

    vr_w = np.dot(thrust_direction_r.T, velocity_body)
    vl_w = np.dot(thrust_direction_l.T, velocity_body)

    # Diameter and conversion to rev/s
    D = 17 * 0.0254
    n = rpm / 60.0

    # Compute advance ratios for each motor
    j[0] = vr_w[0] / (n[0] * D)
    j[3] = vr_w[0] / (n[3] * D)
    j[1] = vl_w[0] / (n[1] * D)
    j[2] = vl_w[0] / (n[2] * D)

    # Calculate C_t and C_Q for each motor
    ct[0] = calculate_ct(rpm[0], j[0])
    ct[3] = calculate_ct(rpm[3], j[3])
    ct[2] = calculate_ct(rpm[2], j[2])
    ct[1] = calculate_ct(rpm[1], j[1])
    cq[0] = calculate_cq(rpm[0], j[0])
    cq[3] = calculate_cq(rpm[3], j[3])
    cq[2] = calculate_cq(rpm[2], j[2])
    cq[1] = calculate_cq(rpm[1], j[1])

    # Compute forces and torques in wing frame
    density = 1.225
    Qw = np.array([
        [cq[0] * density * n[0]**2 * D**5, 0, 0],
        [cq[1] * density * n[1]**2 * D**5, 0, 0],
        [cq[2] * density * n[2]**2 * D**5, 0, 0],
        [cq[3] * density * n[3]**2 * D**5, 0, 0]
    ])
    Fw = np.array([
        [ct[0] * density * n[0]**2 * D**5, 0, 0],
        [ct[1] * density * n[1]**2 * D**5, 0, 0],
        [ct[2] * density * n[2]**2 * D**5, 0, 0],
        [ct[3] * density * n[3]**2 * D**5, 0, 0]
    ])

    # Define lever arms in wing frame
    rw = [np.array([0, 0, 0]),
          np.array([0, -0.5, 0]),
          np.array([0, 0, 0]),
          np.array([0, 0.5, 0])]

    # Compute positions adjusted for thrust direction and offsets
    offset = np.array([-(9.33E-6 * Tilt_progress**2 + 7.96E-4 * Tilt_progress - 0.547 + 0.13),
                       0.725 / 2, 0])
    r0 = np.dot(thrust_direction_r, rw[0]) + offset
    r3 = np.dot(thrust_direction_r, rw[3]) + offset
    offset_left = np.array([-(9.33E-6 * Tilt_progress**2 + 7.96E-4 * Tilt_progress - 0.547 + 0.13),
                            -0.725 / 2, 0])
    r1 = np.dot(thrust_direction_l, rw[1]) + offset_left
    r2 = np.dot(thrust_direction_l, rw[2]) + offset_left

    F0 = np.dot(thrust_direction_r, Fw[0])
    F3 = np.dot(thrust_direction_r, Fw[3])
    F1 = np.dot(thrust_direction_l, Fw[1])
    F2 = np.dot(thrust_direction_l, Fw[2])

    Q0 = np.dot(thrust_direction_r, Qw[0])
    Q1 = np.dot(thrust_direction_l, Qw[1])
    Q2 = np.dot(thrust_direction_l, -Qw[2])
    Q3 = np.dot(thrust_direction_r, -Qw[3])

    # Calculate moments using cross product
    M0 = np.cross(r0, F0)
    M1 = np.cross(r1, F1)
    M2 = np.cross(r2, F2)
    M3 = np.cross(r3, F3)
    prop_thrust_realtime = F0 + F1 + F2 + F3
    prop_torque = M0 + M1 + M2 + M3
    moment = Q0 + Q1 + Q2 + Q3

    return prop_thrust_realtime, prop_torque, moment


# Control Allocation Matrix
def Control_Allocation_Matrix(F_desired, tau_x, tau_y, tau_z,Tilt_progress):
    """
    Compute quadrotor motor speeds (RPM) based on desired total thrust and torques.

    Parameters:
        F_desired (float): Desired total thrust (N)
        tau_x (float): Desired roll torque about the x-axis (N·m)
        tau_y (float): Desired pitch torque about the y-axis (N·m)
        tau_z (float): Desired yaw torque about the z-axis (N·m)

    Returns:
        numpy.ndarray: Motor speeds [w1, w2, w3, w4] in RPM.
    """
    # Set Tilt_progress to 0 for the motor control computation.
    #Tilt_progress = 0.0
    # Compute adjustment factor "d" (dependent on tilt progress).
    d = -(9.33E-6 * Tilt_progress**2 + 7.96E-4 * Tilt_progress - 0.547 + 0.13)
    # Use half the arm length for moment arm calculations.
    L = 0.725 / 2
    # Motor coefficients for thrust and torque.
    k_f = -4E-7     
    k_tau = -2E-8    
    # Coefficient matrix A mapping [w1², w2², w3², w4²] to thrust and torques.
    A = np.array([
        [k_f,              k_f,              k_f,              k_f             ],  # Total thrust
        [-L * k_f,         L * k_f,          L * k_f,         -L * k_f        ],  # Roll torque (tau_x)
        [-d * k_f,         (0.5 - d) * k_f,   -d * k_f,         (0.5 - d) * k_f ],  # Pitch torque (tau_y)
        [-k_tau,           -k_tau,            k_tau,            k_tau           ]   # Yaw torque (tau_z)
    ])
    # Desired output vector.
    b = np.array([F_desired, tau_x, tau_y, tau_z])
    w_squared = np.linalg.pinv(A) @ b
    w_squared = np.maximum(w_squared, 0)
    w = np.sqrt(w_squared)
    w = np.clip(w, 100, 12000)

    return w

# Control Allocation Matrix
def Control_Allocation_Matrix_F(F_desired, tau_x, tau_y, tau_z,Tilt_progress):
    """
    Compute quadrotor motor speeds (RPM) based on desired total thrust and torques.

    Parameters:
        F_desired (float): Desired total thrust (N)
        tau_x (float): Desired roll torque about the x-axis (N·m)
        tau_y (float): Desired pitch torque about the y-axis (N·m)
        tau_z (float): Desired yaw torque about the z-axis (N·m)

    Returns:
        numpy.ndarray: Motor speeds [w1, w2, w3, w4] in RPM.
    """
    # Set Tilt_progress to 0 for the motor control computation.
    #Tilt_progress = 0.0
    # Compute adjustment factor "d" (dependent on tilt progress).
    d = -(9.33E-6 * Tilt_progress**2 + 7.96E-4 * Tilt_progress - 0.547 + 0.13)
    # Use half the arm length for moment arm calculations.
    L = 0.725 / 2
    # Motor coefficients for thrust and torque.
    k_f = -4E-7     
    k_tau = -2E-8    
    thrust_direction_r = prop_thrust_direction_right(Tilt_progress)
    if Tilt_progress == 0:
        thrust_direction_r = np.array([[0, -1, 0],
                                       [0, 0, 1],
                                       [-1, 0, 0]])
    thrust_direction_l = prop_thrust_direction_left(Tilt_progress)
    if Tilt_progress == 0:
        thrust_direction_l = np.array([[0, 1, 0],
                                       [0, 0, -1],
                                       [-1, 0, 0]])
    direction=np.array([1, 0, 0])
    F0 = np.dot(thrust_direction_r, direction)
    F3 = np.dot(thrust_direction_r, direction)
    F1 = np.dot(thrust_direction_l, direction)
    F2 = np.dot(thrust_direction_l, direction)

    sin0=F0[2]/math.sqrt(F0[0]**2 + F0[1]**2 + F0[2]**2) 
    sin3=F3[2]/math.sqrt(F3[0]**2 + F3[1]**2 + F3[2]**2)
    sin1=F1[2]/math.sqrt(F1[0]**2 + F1[1]**2 + F1[2]**2)
    sin2=F2[2]/math.sqrt(F2[0]**2 + F2[1]**2 + F2[2]**2)
    sin0=abs(sin0)
    sin1=abs(sin1)
    sin2=abs(sin2)
    sin3=abs(sin3)
    Q0 = np.dot(thrust_direction_r, direction)
    Q1 = np.dot(thrust_direction_l, direction)
    Q2 = np.dot(thrust_direction_l, direction)
    Q3 = np.dot(thrust_direction_r, direction)
    rw = [np.array([0, 0, 0]),
          np.array([0, -0.5, 0]),
          np.array([0, 0, 0]),
          np.array([0, 0.5, 0])]    
    r0 = np.dot(thrust_direction_r, rw[0])
    r3 = np.dot(thrust_direction_r, rw[3])
    r1 = np.dot(thrust_direction_l, rw[1])
    r2 = np.dot(thrust_direction_l, rw[2])

    # Coefficient matrix A mapping [w1², w2², w3², w4²] to thrust and torques.
    A = np.array([
        [k_f*sin0,              k_f*sin1,              k_f*sin2,              k_f*sin3             ],  # Total thrust
        [-(L+abs(r0[1])) * k_f*sin0,         (L+abs(r1[1])) * k_f*sin1,          (L+abs(r2[1])) * k_f*sin2,         -(L+abs(r3[1])) * k_f*sin3        ],  # Roll torque (tau_x)
        [-d * k_f*sin0,         (0.5 - d) * k_f*sin1,   -d * k_f*sin2,         (0.5 - d) * k_f*sin3 ],  # Pitch torque (tau_y)
        [-k_tau*sin0,           -k_tau*sin1,            k_tau*sin2,            k_tau*sin3           ]   # Yaw torque (tau_z)
    ])
    # Desired output vector.
    b = np.array([F_desired, tau_x, tau_y, tau_z])
    w_squared = np.linalg.pinv(A) @ b
    w_squared = np.maximum(w_squared, 0)
    w = np.sqrt(w_squared)
    w = np.clip(w, 100, 12000)

    return w

def interpolate_tilt_progress(
    data: pd.DataFrame, tilt_progress: float
) -> Tuple[float, pd.DataFrame, float, pd.DataFrame]:
    """
    Returns two subsets of data corresponding to the two closest Tilt_progress values.
    """
    tilt_values = sorted(data['Tilt_progress'].unique())
    if tilt_progress < tilt_values[0]:
        t1, t2 = tilt_values[0], tilt_values[1]
    elif tilt_progress > tilt_values[-1]:
        t1, t2 = tilt_values[-2], tilt_values[-1]
    else:
        t1 = max(t for t in tilt_values if t <= tilt_progress)
        t2 = min(t for t in tilt_values if t >= tilt_progress)

    data_t1 = data[data['Tilt_progress'] == t1]
    data_t2 = data[data['Tilt_progress'] == t2]

    return t1, data_t1, t2, data_t2

# --- Propeller Performance ---

# Define coefficients for C_Q based on rpm.
CQ_COEFFICIENTS: Dict[int, Tuple[float, float, float]] = {
    1000: (-0.013, 0.0033, 0.0048),
    2000: (-0.014, 0.0038, 0.0044),
    3000: (-0.0145, 0.004, 0.0042),
    4000: (-0.0148, 0.0041, 0.0041),
    5000: (-0.0151, 0.0043, 0.0041),
    6000: (-0.0154, 0.0045, 0.004),
    7000: (-0.0157, 0.0044, 0.004),
    8000: (-0.016, 0.0045, 0.0041),
    9000: (-0.0164, 0.0046, 0.0041),
    10000: (-0.0168, 0.0047, 0.0042),
    11000: (-0.017, 0.0047, 0.0043),
    12000: (-0.016, 0.0038, 0.0045),
}

cq_rpm_values = np.array(list(CQ_COEFFICIENTS.keys()))
cq_coeff_array = np.array(list(CQ_COEFFICIENTS.values()))

# Define coefficients for C_t based on rpm.
CT_COEFFICIENTS: Dict[int, Tuple[float, float, float]] = {
    12000: (-0.1203, -0.0764, 0.0906),
    11000: (-0.114, -0.0771, 0.0889),
    10000: (-0.108, -0.077, 0.0875),
    9000:  (-0.1062, -0.077, 0.0863),
    8000:  (-0.1039, -0.0767, 0.0852),
    7000:  (-0.1015, -0.0766, 0.0844),
    6000:  (-0.101, -0.0764, 0.0837),
    5000:  (-0.0986, -0.0763, 0.0831),
    4000:  (-0.0981, -0.0759, 0.0826),
    3000:  (-0.0979, -0.0755, 0.0822),
    2000:  (-0.098, -0.0753, 0.0819),
    1000:  (-0.0994, -0.0747, 0.0815),
}

rpm_values = np.array(list(CT_COEFFICIENTS.keys()))
coeff_array = np.array(list(CT_COEFFICIENTS.values()))

def calculate_ct(rpm: float, j: float) -> float:
    """
    Calculates C_t for given rpm and advance ratio j.
    """
    a_interp = np.interp(rpm, rpm_values, coeff_array[:, 0])
    b_interp = np.interp(rpm, rpm_values, coeff_array[:, 1])
    c_interp = np.interp(rpm, rpm_values, coeff_array[:, 2])
    return a_interp * j**2 + b_interp * j + c_interp

def calculate_cq(rpm: float, j: float) -> float:
    """
    Calculates C_Q for given rpm and advance ratio j.
    """
    a_interp = np.interp(rpm, cq_rpm_values, cq_coeff_array[:, 0])
    b_interp = np.interp(rpm, cq_rpm_values, cq_coeff_array[:, 1])
    c_interp = np.interp(rpm, cq_rpm_values, cq_coeff_array[:, 2])
    return a_interp * j**2 + b_interp * j + c_interp

def calculate_tilt_progress(t: float, t_start: float) -> float:
    """
    Computes the tilt progress percentage given current and start times.
    Transition is performed over 8 seconds.
    """
    t_end = t_start + 8.0
    if t < t_start:
        return 0.0
    elif t > t_end:
        return 100.0
    else:
        return (t - t_start) / (t_end - t_start) * 100.0


def prop_thrust_direction_right(Tilt_progress: float) -> np.ndarray:
    """
    Computes and returns the propeller thrust direction matrix for the right side.
    """
    mu1 = 1 / math.sqrt(3)
    mu2 = -1 / math.sqrt(3)
    mu3 = -1 / math.sqrt(3)
    theta = np.radians(120 - 120 * Tilt_progress / 100)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    R_w = np.array([
        [cos_theta + mu1**2 * (1 - cos_theta),
         mu2 * mu1 * (1 - cos_theta) - mu3 * sin_theta,
         mu3 * mu1 * (1 - cos_theta) + mu2 * sin_theta],
        [mu1 * mu2 * (1 - cos_theta) + mu3 * sin_theta,
         cos_theta + mu2**2 * (1 - cos_theta),
         mu2 * mu3 * (1 - cos_theta) - mu1 * sin_theta],
        [mu1 * mu3 * (1 - cos_theta) - mu2 * sin_theta,
         mu2 * mu3 * (1 - cos_theta) + mu1 * sin_theta,
         cos_theta + mu3**2 * (1 - cos_theta)]
    ])
    return R_w.T

def prop_thrust_direction_left(Tilt_progress: float) -> np.ndarray:
    """
    Computes and returns the propeller thrust direction matrix for the left side.
    """
    mu1 = -1 / math.sqrt(3)
    mu2 = -1 / math.sqrt(3)
    mu3 = 1 / math.sqrt(3)
    theta = np.radians(120 - 120 * Tilt_progress / 100)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    R_w = np.array([
        [cos_theta + mu1**2 * (1 - cos_theta),
         mu2 * mu1 * (1 - cos_theta) - mu3 * sin_theta,
         mu3 * mu1 * (1 - cos_theta) + mu2 * sin_theta],
        [mu1 * mu2 * (1 - cos_theta) + mu3 * sin_theta,
         cos_theta + mu2**2 * (1 - cos_theta),
         mu2 * mu3 * (1 - cos_theta) - mu1 * sin_theta],
        [mu1 * mu3 * (1 - cos_theta) - mu2 * sin_theta,
         mu2 * mu3 * (1 - cos_theta) + mu1 * sin_theta,
         cos_theta + mu3**2 * (1 - cos_theta)]
    ])
    return R_w.T



# --- Coordinate Transformations ---

def body_to_inertial(forces: np.ndarray, phi: float, theta: float, psi: float) -> np.ndarray:
    """
    Converts a force vector from body frame to inertial frame.
    """
    if not np.isfinite(phi) or not np.isfinite(theta) or not np.isfinite(psi):
        logger.error(f"Invalid Euler angles: phi={phi}, theta={theta}, psi={psi}")
        return np.zeros(3)

    cphi, sphi = np.cos(phi), np.sin(phi)
    ctheta, stheta = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)

    R = np.array([
        [cpsi * ctheta, cpsi * stheta * sphi - spsi * cphi, cpsi * stheta * cphi + spsi * sphi],
        [spsi * ctheta, spsi * stheta * sphi + cpsi * cphi, spsi * stheta * cphi - cpsi * sphi],
        [-stheta, ctheta * sphi, ctheta * cphi]
    ])
    return R @ forces

def inertial_to_body(velocity_inertial: np.ndarray, phi: float, theta: float, psi: float) -> np.ndarray:
    """
    Converts a velocity vector from inertial to body frame.
    """
    cphi, sphi = np.cos(phi), np.sin(phi)
    ctheta, stheta = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)

    R_bi = np.array([
        [cpsi * ctheta, spsi * ctheta, -stheta],
        [cpsi * stheta * sphi - spsi * cphi, spsi * stheta * sphi + cpsi * cphi, ctheta * sphi],
        [cpsi * stheta * cphi + spsi * sphi, spsi * stheta * cphi - cpsi * sphi, ctheta * cphi]
    ])
    return R_bi @ velocity_inertial


def wind_to_body(alpha, beta):
    """
    计算风轴系到体轴系的旋转矩阵

    参数:
    alpha: float, 迎角 (单位: 弧度)
    beta: float, 侧滑角 (单位: 弧度)

    返回:
    numpy.ndarray: 风轴到体轴的旋转矩阵 (3x3)
    """
    cos_alpha = np.cos(alpha)
    sin_alpha = np.sin(alpha)
    cos_beta = np.cos(beta)
    sin_beta = np.sin(beta)

    R_bw = np.array([
        [cos_alpha * cos_beta, sin_beta, sin_alpha * cos_beta],
        [-cos_alpha * sin_beta, cos_beta, -sin_alpha * sin_beta],
        [-sin_alpha, 0, cos_alpha]
    ])
    
    return R_bw
# --- Interpolation Utilities ---

def linear_interpolate(x: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """
    Performs linear interpolation.
    If x1 and x2 are equal, returns y1.
    """
    if x2 == x1:
        return y1
    return y1 + (x - x1) * (y2 - y1) / (x2 - x1)

def find_nearest(data: pd.DataFrame, col: str, value: float) -> pd.Series:
    """
    Returns the row with the nearest value in the specified column.
    """
    return data.iloc[(data[col] - value).abs().argmin()]

def bilinear_interpolate1(
    data: pd.DataFrame, input_delta_z: float, input_alpha: float
) -> Tuple[bool, Union[None, float], Union[None, float], Union[None, float]]:
    """
    Performs bilinear interpolation based on Delta_z and Alpha.

    Returns:
        success flag, interpolated CL, CD, and Cmt.
    """
    if data.empty:
        return False, None, None, None

    delta_z_values = sorted(data['Delta_z'].unique())
    alpha_values = sorted(data['Longitudinal_Alpha'].unique())

    # Determine bounds for delta_z
    if input_delta_z < delta_z_values[0]:
        z1, z2 = delta_z_values[0], delta_z_values[1]
    elif input_delta_z > delta_z_values[-1]:
        z1, z2 = delta_z_values[-2], delta_z_values[-1]
    else:
        z1 = max(z for z in delta_z_values if z <= input_delta_z)
        z2 = min(z for z in delta_z_values if z >= input_delta_z)

    # Determine bounds for alpha
    if input_alpha < alpha_values[0]:
        a1, a2 = alpha_values[0], alpha_values[1]
    elif input_alpha > alpha_values[-1]:
        a1, a2 = alpha_values[-2], alpha_values[-1]
    else:
        a1 = max(a for a in alpha_values if a <= input_alpha)
        a2 = min(a for a in alpha_values if a >= input_alpha)

    # Get neighboring data points
    Q11_candidates = data[np.isclose(data['Delta_z'], z1) & np.isclose(data['Longitudinal_Alpha'], a1)]
    Q12_candidates = data[np.isclose(data['Delta_z'], z1) & np.isclose(data['Longitudinal_Alpha'], a2)]
    Q21_candidates = data[np.isclose(data['Delta_z'], z2) & np.isclose(data['Longitudinal_Alpha'], a1)]
    Q22_candidates = data[np.isclose(data['Delta_z'], z2) & np.isclose(data['Longitudinal_Alpha'], a2)]

    Q11 = Q11_candidates.iloc[0] if not Q11_candidates.empty else find_nearest(data, 'Delta_z', z1)
    Q12 = Q12_candidates.iloc[0] if not Q12_candidates.empty else find_nearest(data, 'Delta_z', z1)
    Q21 = Q21_candidates.iloc[0] if not Q21_candidates.empty else find_nearest(data, 'Delta_z', z2)
    Q22 = Q22_candidates.iloc[0] if not Q22_candidates.empty else find_nearest(data, 'Delta_z', z2)

    # Interpolate for each aerodynamic coefficient
    CL_z1 = linear_interpolate(input_alpha, a1, Q11['Longitudinal_CL'], a2, Q12['Longitudinal_CL'])
    CD_z1 = linear_interpolate(input_alpha, a1, Q11['Longitudinal_CD'], a2, Q12['Longitudinal_CD'])
    Cmt_z1 = linear_interpolate(input_alpha, a1, Q11['Longitudinal_Cmt'], a2, Q12['Longitudinal_Cmt'])

    CL_z2 = linear_interpolate(input_alpha, a1, Q21['Longitudinal_CL'], a2, Q22['Longitudinal_CL'])
    CD_z2 = linear_interpolate(input_alpha, a1, Q21['Longitudinal_CD'], a2, Q22['Longitudinal_CD'])
    Cmt_z2 = linear_interpolate(input_alpha, a1, Q21['Longitudinal_Cmt'], a2, Q22['Longitudinal_Cmt'])

    result_CL = linear_interpolate(input_delta_z, z1, CL_z1, z2, CL_z2)
    result_CD = linear_interpolate(input_delta_z, z1, CD_z1, z2, CD_z2)
    result_Cmt = linear_interpolate(input_delta_z, z1, Cmt_z1, z2, Cmt_z2)

    return True, result_CL, result_CD, result_Cmt

def bilinear_interpolate2(
    data: pd.DataFrame, input_alpha: float, input_beta: float
) -> Tuple[bool, Union[None, float], Union[None, float]]:
    """
    Performs bilinear interpolation based on Alpha and Beta.

    Returns:
        success flag, interpolated CL and CD.
    """
    if data.empty:
        return False, None, None

    alpha_values = sorted(data['Lateral_Alpha'].unique())
    beta_values = sorted(data['Lateral_Beta'].unique())

    # Determine bounds for alpha
    if input_alpha < alpha_values[0]:
        a1, a2 = alpha_values[0], alpha_values[1]
    elif input_alpha > alpha_values[-1]:
        a1, a2 = alpha_values[-2], alpha_values[-1]
    else:
        a1 = max(a for a in alpha_values if a <= input_alpha)
        a2 = min(a for a in alpha_values if a >= input_alpha)

    # Determine bounds for beta
    if input_beta < beta_values[0]:
        b1, b2 = beta_values[0], beta_values[1]
    elif input_beta > beta_values[-1]:
        b1, b2 = beta_values[-2], beta_values[-1]
    else:
        b1 = max(b for b in beta_values if b <= input_beta)
        b2 = min(b for b in beta_values if b >= input_beta)

    # Get neighboring data points
    Q11_candidates = data[np.isclose(data['Lateral_Alpha'], a1) & np.isclose(data['Lateral_Beta'], b1)]
    Q12_candidates = data[np.isclose(data['Lateral_Alpha'], a1) & np.isclose(data['Lateral_Beta'], b2)]
    Q21_candidates = data[np.isclose(data['Lateral_Alpha'], a2) & np.isclose(data['Lateral_Beta'], b1)]
    Q22_candidates = data[np.isclose(data['Lateral_Alpha'], a2) & np.isclose(data['Lateral_Beta'], b2)]

    Q11 = Q11_candidates.iloc[0] if not Q11_candidates.empty else find_nearest(data, 'Lateral_Alpha', a1)
    Q12 = Q12_candidates.iloc[0] if not Q12_candidates.empty else find_nearest(data, 'Lateral_Alpha', a1)
    Q21 = Q21_candidates.iloc[0] if not Q21_candidates.empty else find_nearest(data, 'Lateral_Alpha', a2)
    Q22 = Q22_candidates.iloc[0] if not Q22_candidates.empty else find_nearest(data, 'Lateral_Alpha', a2)

    # Interpolate for aerodynamic coefficients
    CL_a1 = linear_interpolate(input_beta, b1, Q11['Longitudinal_deltaBeta_CL'], b2, Q12['Longitudinal_deltaBeta_CL'])
    CD_a1 = linear_interpolate(input_beta, b1, Q11['Longitudinal_deltaBeta_CD'], b2, Q12['Longitudinal_deltaBeta_CD'])
    CL_a2 = linear_interpolate(input_beta, b1, Q21['Longitudinal_deltaBeta_CL'], b2, Q22['Longitudinal_deltaBeta_CL'])
    CD_a2 = linear_interpolate(input_beta, b1, Q21['Longitudinal_deltaBeta_CD'], b2, Q22['Longitudinal_deltaBeta_CD'])

    result_CL = linear_interpolate(input_alpha, a1, CL_a1, a2, CL_a2)
    result_CD = linear_interpolate(input_alpha, a1, CD_a1, a2, CD_a2)

    return True, result_CL, result_CD


# ----------------------- 构造 Lateral_deltay 数据 -----------------------
data_deltay = {
    "Lateral_Alpha": np.array([-4, -4, -4, 0, 0, 0, 8, 8, 8,
                               -4, -4, -4, 0, 0, 0, 8, 8, 8,
                               -4, -4, -4, 0, 0, 0, 8, 8, 8]) * np.pi / 180,
    "Lateral_Beta": np.array([-4, 0, 4, -4, 0, 4, -4, 0, 4,
                              -4, 0, 4, -4, 0, 4, -4, 0, 4,
                              -4, 0, 4, -4, 0, 4, -4, 0, 4]) * np.pi / 180,
    "Delat_y": np.array([0, 0, 0, 0, 0, 0, 0, 0, 0,
                         15, 15, 15, 15, 15, 15, 15, 15, 15,
                         -15, -15, -15, -15, -15, -15, -15, -15, -15]) * np.pi / 180,
    "Lateral_deltay_Cc": [0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0.041749, 0.045961, 0.044775, 0.04456, 0.039825, 0.045347, 0.043842, 0.047471, 0.045986,
                           -0.041299, -0.044405, -0.039276, -0.044561, -0.040028, -0.043281, -0.043524, -0.045138, -0.042583],
    "Lateral_deltay_Clt": [0, 0, 0, 0, 0, 0, 0, 0, 0,
                            0.004554, 0.004955, 0.004777, 0.005194, 0.004527, 0.005241, 0.004551, 0.004972, 0.004503,
                            -0.00463, -0.005024, -0.004483, -0.004717, -0.004045, -0.004492, -0.004699, -0.004996, -0.005057],
    "Lateral_deltay_Cnt": [0, 0, 0, 0, 0, 0, 0, 0, 0,
                            -0.011598, -0.012949, -0.01229, -0.012493, -0.011116, -0.012729, -0.012489, -0.013145, -0.012608,
                            0.011699, 0.012732, 0.011307, 0.012485, 0.011438, 0.012474, 0.012157, 0.012608, 0.0123]
}
df_deltay = pd.DataFrame(data_deltay)
points_deltay = df_deltay[["Lateral_Alpha", "Lateral_Beta", "Delat_y"]].values
values_deltay = df_deltay[["Lateral_deltay_Cc", "Lateral_deltay_Clt", "Lateral_deltay_Cnt"]].values
rbf_deltay = RBFInterpolator(points_deltay, values_deltay, kernel='linear')

# ----------------------- 构造 Lateral_deltax 数据 -----------------------
data_deltax = {
    "Lateral_Alpha": np.array([-4, -4, -4, 0, 0, 0, 8, 8, 8,
                               -4, -4, -4, 0, 0, 0, 8, 8, 8,
                               -4, -4, -4, 0, 0, 0, 8, 8, 8]) * np.pi / 180,
    "Lateral_Beta": np.array([-4, 0, 4, -4, 0, 4, -4, 0, 4,
                              -4, 0, 4, -4, 0, 4, -4, 0, 4,
                              -4, 0, 4, -4, 0, 4, -4, 0, 4]) * np.pi / 180,
    "Delat_x": np.array([-15, -15, -15, -15, -15, -15, -15, -15, -15,
                         0, 0, 0, 0, 0, 0, 0, 0, 0, 15, 15, 15, 15, 15, 15, 15, 15, 15]) * np.pi / 180,
    "Lateral_deltax_Cc": [-0.003174, -0.003696, -0.004109,
                           -0.003373, -0.003788, -0.004424,
                           -0.003483, -0.003358, -0.004091,
                           0, 0, 0,
                           0, 0, 0,
                           0, 0, 0,
                           0.003174, 0.003696, 0.004109,
                           0.003373, 0.003788, 0.004424,
                           0.003483, 0.003358, 0.004091],
    "Lateral_deltax_Clt": [-0.051042, -0.050799, -0.050632,
                             -0.057556, -0.057268, -0.056718,
                             -0.053008, -0.052492, -0.052187,
                             0, 0, 0,
                             0, 0, 0,
                             0, 0, 0,
                             0.051042, 0.050799, 0.050632,
                             0.057556, 0.057268, 0.056718,
                             0.053008, 0.052492, 0.052187],
    "Lateral_deltax_Cnt": [0.00339, 0.003487, 0.00343,
                             0.001674, 0.001577, 0.001695,
                             -0.00263, -0.002695, -0.002746,
                             0, 0, 0,
                             0, 0, 0,
                             0, 0, 0,
                             -0.00339, -0.003487, -0.00343,
                             -0.001674, -0.001577, -0.001695,
                             0.00263, 0.002695, 0.002746]
}
df_deltax = pd.DataFrame(data_deltax)
points_deltax = df_deltax[["Lateral_Alpha", "Lateral_Beta", "Delat_x"]].values
values_deltax = df_deltax[["Lateral_deltax_Cc", "Lateral_deltax_Clt", "Lateral_deltax_Cnt"]].values
rbf_deltax = RBFInterpolator(points_deltax, values_deltax, kernel='linear')

# ----------------------- 构造 Lateral_base 数据 -----------------------
data_base = {
    "Lateral_Alpha": np.array([-4, -4, -4, 0, 0, 0, 8, 8, 8]) * np.pi / 180,
    "Lateral_Beta": np.array([-4, 0, 4, -4, 0, 4, -4, 0, 4]) * np.pi / 180,
    "Lateral_base_Cc": [0.033902, -0.001327, -0.035561,
                          0.035924, -0.001121, -0.037448,
                          0.028503, -0.002367, -0.031194],
    "Lateral_base_Clt": [-0.000193, -0.001722, -0.002956,
                           -0.000038, -0.001678, -0.003058,
                           0.000087, -0.000907, -0.001354],
    "Lateral_base_Cnt": [-0.004829, 0.000201, 0.005173,
                           -0.005377, 0.000011, 0.005545,
                           -0.003853, 0.000435, 0.004358]
}
df_base = pd.DataFrame(data_base)
points_base = df_base[["Lateral_Alpha", "Lateral_Beta"]].values
values_base = df_base[["Lateral_base_Cc", "Lateral_base_Clt", "Lateral_base_Cnt"]].values
rbf_base = RBFInterpolator(points_base, values_base, kernel='linear')

# ----------------------- 综合插值函数 -----------------------
def compute_total_values(alpha, beta, delat_x, delat_y):
    """
    给定 alpha, beta, delat_x 和 delat_y，分别对 Lateral_deltay、Lateral_deltax、Lateral_base 进行插值，
    然后将三个结果按元素相加，返回最终的 Cc, Clt 和 Cnt。
    """
    # 对 deltay 数据进行插值
    query_deltay = np.array([[alpha, beta, delat_y]])
    result_deltay = rbf_deltay(query_deltay)[0]
    
    # 对 deltax 数据进行插值
    query_deltax = np.array([[alpha, beta, delat_x]])
    result_deltax = rbf_deltax(query_deltax)[0]
    
    # 对 base 数据进行插值（二维插值）
    query_base = np.array([[alpha, beta]])
    result_base = rbf_base(query_base)[0]
    
    # 三个结果相加
    final_result = result_deltay + result_deltax + result_base
    return final_result
# ----------------------- 构造 Longitudinal 数据 -----------------------
data_longitudinal = {
    "Tilt_progress": [100]*30+[75]*30+[50]*30+[25]*30+[0]*30,
    "Delta_z": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                -15, -15, -15, -15, -15, -15, -15, -15, -15, -15,
                15, 15, 15, 15, 15, 15, 15, 15, 15, 15,]*5,
    "Longitudinal_Alpha": [-7, -4, -2, 0, 2, 4, 6, 8, 10, 12]*15,
    "Longitudinal_CL": [-0.322896, -0.057569, 0.135616, 0.327809, 0.537808, 0.733371, 0.916335, 1.080842, 1.179386, 1.23351, -0.370115, -0.115591, 0.076706, 0.269433, 0.472606, 0.668564, 0.853318, 1.014277, 1.113568, 1.168512, -0.266179, -0.002184, 0.188249, 0.377402, 0.582187, 0.784132, 0.976982, 1.128486, 1.233786, 1.280619, 0.566497, 0.779711, 0.840904, 0.887573, 0.906202, 0.868962, 0.89216, 0.915005, 0.919777, 0.904168, 0.518492, 0.721882, 0.776737, 0.837326, 0.854217, 0.807997, 0.83313, 0.856938, 0.861657, 0.854553, 0.619785, 0.837182, 0.887984, 0.936108, 0.95097, 0.905653, 0.931596, 0.972685, 0.966629, 0.945123, 0.584892, 0.637889, 0.692259, 0.749058, 0.804956, 0.809288, 0.745254, 0.725713, 0.7058, 0.699615, 0.546575, 0.591536, 0.653351, 0.705754, 0.773737, 0.773628, 0.698878, 0.682173, 0.659485, 0.659955, 0.641702, 0.689364, 0.753691, 0.809804, 0.85003, 0.871716, 0.792284, 0.768449, 0.748309, 0.739943, 0.197116, 0.2242, 0.249979, 0.226244, 0.22789, 0.20249, 0.219542, 0.250874, 0.250009, 0.244622, 0.150399, 0.186488, 0.203793, 0.181572, 0.180225, 0.156668, 0.184987, 0.200107, 0.20837, 0.214309, 0.264613, 0.28965, 0.311718, 0.286271, 0.279826, 0.263659, 0.28299, 0.303405, 0.301067, 0.30593, -0.152198, -0.103662, -0.064025, -0.031954, 0.002461, 0.038629, 0.069307, 0.106155, 0.129081, 0.158363, -0.197962, -0.160046, -0.118142, -0.084863, -0.0389, -0.005362, 0.034758, 0.076692, 0.093995, 0.121754, -0.118802, -0.078143, -0.025011, 0.00475, 0.048351, 0.078902, 0.107517, 0.148038, 0.176001, 0.190822],
    "Longitudinal_CD": [0.062095, 0.025101, 0.02187, 0.022224, 0.025997, 0.031833, 0.041563, 0.054392, 0.070023, 0.092429, 0.073726, 0.031039, 0.027365, 0.026195, 0.029027, 0.034002, 0.04155, 0.054132, 0.067974, 0.089548, 0.05775, 0.02791, 0.027002, 0.027567, 0.03149, 0.038633, 0.048703, 0.06269, 0.078468, 0.103426, 0.09561, 0.120976, 0.15317, 0.183942, 0.221336, 0.285225, 0.326614, 0.365316, 0.408902, 0.457157, 0.103496, 0.126819, 0.15884, 0.185742, 0.222685, 0.28526, 0.325842, 0.361845, 0.404558, 0.452615, 0.097882, 0.124216, 0.159249, 0.189301, 0.227875, 0.290608, 0.333968, 0.374876, 0.417884, 0.466403, 0.308161, 0.361124, 0.392742, 0.43054, 0.48197, 0.523171, 0.53763, 0.559954, 0.587982, 0.612849, 0.31752, 0.367511, 0.403149, 0.43983, 0.491109, 0.53493, 0.541388, 0.566735, 0.597437, 0.618987, 0.312332, 0.364967, 0.402647, 0.443183, 0.488285, 0.538538, 0.546443, 0.570669, 0.600542, 0.626969, 0.378957, 0.372796, 0.382813, 0.372338, 0.379124, 0.377022, 0.387131, 0.40124, 0.400382, 0.406269, 0.386044, 0.376725, 0.384337, 0.37411, 0.383256, 0.37633, 0.393613, 0.395428, 0.396622, 0.403237, 0.397303, 0.39421, 0.399639, 0.392981, 0.404006, 0.40234, 0.418493, 0.427386, 0.430114, 0.433766, 0.251993, 0.235621, 0.227664, 0.22675, 0.22226, 0.220663, 0.231599, 0.248604, 0.256257, 0.270216, 0.252578, 0.234624, 0.230922, 0.223872, 0.215028, 0.21273, 0.227127, 0.235279, 0.244873, 0.25868, 0.252072, 0.234784, 0.232509, 0.230614, 0.227096, 0.223887, 0.234519, 0.249332, 0.264311, 0.281532],
    "Longitudinal_Cmt": [
  0.080977, 0.013896, -0.001163, -0.022939, -0.062223, -0.077363, -0.09127, -0.11039, -0.128804, -0.150324,
  0.309133, 0.271616, 0.251803, 0.21806, 0.199188, 0.193591, 0.179209, 0.174478, 0.165539, 0.13641,
  -0.177151, -0.231798, -0.248862, -0.264978, -0.281017, -0.321625, -0.367044, -0.357528, -0.363319, -0.384118,
  -0.213736, -0.36998, -0.408464, -0.446618, -0.494274, -0.391905, -0.436746, -0.478685, -0.52891, -0.570559,
  0.001379, -0.117224, -0.151133, -0.227296, -0.263133, -0.150291, -0.182741, -0.214667, -0.267482, -0.339818,
  -0.456856, -0.618964, -0.652278, -0.682681, -0.711743, -0.598453, -0.643056, -0.709628, -0.754516, -0.760941,
  -0.401226, -0.465944, -0.520066, -0.578167, -0.665724, -0.687967, -0.688556, -0.685483, -0.689305, -0.69133,
  -0.18665, -0.245203, -0.26323, -0.360442, -0.452401, -0.467604, -0.445019, -0.436947, -0.450291, -0.465959,
  -0.627734, -0.710092, -0.762221, -0.816557, -0.876523, -0.921613, -0.896142, -0.886497, -0.882752, -0.883681,
  -0.127617, -0.178183, -0.180354, -0.125144, -0.128071, -0.163567, -0.205221, -0.238545, -0.218789, -0.235569,
  0.100453, 0.045891, 0.062408, 0.100477, 0.091472, 0.059314, 0.015356, -0.005193, -0.001258, -0.028425,
  -0.346155, -0.409838, -0.406458, -0.321803, -0.335265, -0.388343, -0.42879, -0.42742, -0.413993, -0.418515,
  0.263848, 0.149221, 0.068054, 0.025689, 0.010402, -0.01929, -0.050986, -0.059157, -0.08002, -0.106499,
  0.465227, 0.380821, 0.301012, 0.248811, 0.217098, 0.176656, 0.15074, 0.13396, 0.112533, 0.08644, 0.058846,
  -0.059883, -0.124546, -0.165675, -0.187035, -0.218526, -0.218447, -0.23476, -0.237356, -0.275381]
}

df_longitudinal = pd.DataFrame(data_longitudinal)
points_longitudinal = df_longitudinal[["Tilt_progress", "Delta_z", "Longitudinal_Alpha"]].values
values_longitudinal = df_longitudinal[["Longitudinal_CL", "Longitudinal_CD", "Longitudinal_Cmt"]].values
rbf_longitudinal = RBFInterpolator(points_longitudinal, values_longitudinal, kernel='linear')

# ----------------------- 综合插值函数 -----------------------
def compute_longitudinal_values(tilt_progress, delta_z, longitudinal_alpha):
    """
    给定 Tilt_progress, Delta_z 和 Longitudinal_Alpha，分别对 Longitudinal_CL、Longitudinal_CD 和 Longitudinal_Cmt 进行插值，
    返回对应的结果。
    """
    query_point = np.array([[tilt_progress, delta_z, longitudinal_alpha]])
    result = rbf_longitudinal(query_point)[0]
    return result

data_delta_beta = {
    "Tilt_progress": [0]*9+[25]*9+[50]*9+[75]*9+[100]*9,
    "Lateral_Alpha": [-4,-4,-4,0,0,0,8,8,8]*5,
    "Lateral_Beta": [-4,0,4,-4,0,4,-4,0,4]*5,
    "Longitudinal_deltaBeta_CL": [
  0.000733, 0, 0.008351, -0.004826, 0, -0.001079, -0.007357, 0, -0.00297, -0.01127,
  0, -0.022579, 0.008151, 0, -0.007038, -0.002791, 0, -0.003773, -0.007968, 0,
  -0.008168, -0.003167, 0, -0.018357, 0.014718, 0, 0.010604, -0.009634, 0, -0.010695,
  -0.05467, 0, -0.009275, -0.003073, 0, -0.00936, 0.002173, 0, 0.000676, 0.001217,
  0, -0.001422, -0.00669, 0, -0.003011
],
    "Longitudinal_deltaBeta_CD": [
  0.009856, 0, 0.005949, 0.007408, 0, -0.000635, 0.004362, 0, 0.004623, 0.006923,
  0, 0.005018, 0.00767, 0, 0.005813, 0.002255, 0, 0.005646, 0.001102, 0,
  0.003986, -0.000272, 0, -0.003337, 0.009509, 0, 0.009776, 0.001247, 0, 0.003023,
  0.008079, 0, 0.002012, -0.001689, 0, -0.001718, 0.00169, 0, 0.002312, 0.000935,
  0, 0.001281, 0.002317, 0, 0.001063
]
}
df_delta_beta = pd.DataFrame(data_delta_beta)
points_delta_beta = df_delta_beta[["Tilt_progress", "Lateral_Alpha", "Lateral_Beta"]].values
values_delta_beta = df_delta_beta[["Longitudinal_deltaBeta_CL", "Longitudinal_deltaBeta_CD"]].values
rbf_delta_beta = RBFInterpolator(points_delta_beta, values_delta_beta, kernel='linear')

# ----------------------- 综合插值函数 -----------------------
def compute_longitudinal_deltavalues(tilt_progress, Lateral_Alpha, Lateral_Beta):
    """
    给定 Tilt_progress, Delta_z 和 Longitudinal_Alpha，分别对 Longitudinal_CL、Longitudinal_CD 和 Longitudinal_Cmt 进行插值，
    返回对应的结果。
    """
    query_deltapoint = np.array([[tilt_progress, Lateral_Alpha, Lateral_Beta]])
    result = rbf_delta_beta(query_deltapoint)[0]
    return result

def plot_simulation_results_clean(t, state, height_setpoints, velocity_setpoints, delta_z_values,delta_x_values,delta_y_values,
                                   x_setpoints, y_setpoints, vx_setpoints, vy_setpoints,phi_setpoints,theta_setpoints,psi_setpoints,rate_phi_setpoints,rate_theta_setpoints,rate_psi_setpoints):
    fig, ax = plt.subplots(5, 3, figsize=(15, 12))  

    # 位置、速度、欧拉角和角速度的子图
    ax[0, 0].plot(t, state[:, 0], label='x[m]')
    ax[0, 0].plot(t, x_setpoints, label='Target x', linestyle='--')  # 添加x的目标值
    ax[0, 1].plot(t, state[:, 1], label='y[m]')
    ax[0, 1].plot(t, y_setpoints, label='Target y', linestyle='--')  # 添加y的目标值
    ax[0, 2].plot(t, state[:, 2], label='z[m]')
    ax[0, 2].plot(t, height_setpoints, label='Target Height', linestyle='--')  # 添加z的目标值

    ax[1, 0].plot(t, state[:, 3], label='vx[m/s]')
    ax[1, 0].plot(t, vx_setpoints, label='Target vx', linestyle='--')  # 添加vx的目标值
    ax[1, 1].plot(t, state[:, 4], label='vy[m/s]')
    ax[1, 1].plot(t, vy_setpoints, label='Target vy', linestyle='--')  # 添加vy的目标值
    ax[1, 2].plot(t, state[:, 5], label='vz[m/s]')
    ax[1, 2].plot(t, velocity_setpoints, label='Target vz', linestyle='--')  # 添加vz的目标值

    ax[2, 0].plot(t, state[:, 6]*180/np.pi, label='phi[°]')
    ax[2, 0].plot(t, phi_setpoints*180/np.pi, label='Target phi', linestyle='--')  # 添加phi的目标值
    ax[2, 1].plot(t, state[:, 7]*180/np.pi, label='theta[°]')
    ax[2, 1].plot(t, theta_setpoints*180/np.pi, label='Target theta', linestyle='--')  # 添加theta的目标值
    ax[2, 2].plot(t, state[:, 8]*180/np.pi, label='psi[°]')
    ax[2, 2].plot(t, psi_setpoints*180/np.pi, label='Target psi', linestyle='--')  # 添加psi的目标值
    ax[3, 0].plot(t, state[:, 9]*180/np.pi, label='p[°/s]')
    ax[3, 0].plot(t, rate_phi_setpoints*180/np.pi, label='Target p', linestyle='--')  # 添加p的目标值
    ax[3, 1].plot(t, state[:, 10]*180/np.pi, label='q[°/s]')
    ax[3, 1].plot(t, rate_theta_setpoints*180/np.pi, label='Target q', linestyle='--')  # 添加q的目标值
    ax[3, 2].plot(t, state[:, 11]*180/np.pi, label='r[°/s]')
    ax[3, 2].plot(t, rate_psi_setpoints*180/np.pi, label='Target r', linestyle='--')  # 添加r的目标值
    ax[4, 0].plot(t, delta_x_values*180/np.pi, label='delta_x')
    ax[4, 0].set_ylabel('delta_x')
    ax[4, 0].set_title('Delta x Control Output')
    ax[4, 1].plot(t, delta_y_values*180/np.pi, label='delta_y')
    ax[4, 1].set_ylabel('delta_y')
    ax[4, 1].set_title('Delta y Control Output')
    # 绘制delta_z
    ax[4, 2].plot(t, delta_z_values*180/np.pi, label='delta_z')
    ax[4, 2].set_ylabel('delta_z')
    ax[4, 2].set_title('Delta z Control Output')

    # 添加网格和图例
    for row in ax:
        for col in row:
            col.grid()
            col.legend()

    plt.tight_layout()
    plt.show()
