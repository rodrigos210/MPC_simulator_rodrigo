import numpy as np
from ahrs.filters import AngularRate 
from src.util.quaternion_update import quaternion_update_np

# Constants
f_thuster = 1


# Dynamics Function
def dynamics(states, controls, params):
    x, y, z, x_dot, y_dot, z_dot, q0, q1, q2, q3, omega1, omega2, omega3 = states
    u = controls

    Rot = np.array([[1-2*q2**2-2*q3**2, 2*q1*q2-2*q0*q3, 2*q1*q3+2*q0*q2], 
                    [2*q1*q2+2*q0*q3, 1-2*q1**2-2*q3**2, 2*q2*q3-2*q0*q1], 
                    [2*q1*q3-2*q0*q2, 2*q2*q3+2*q0*q1, 1-2*q1**2-2*q2**2]])
    
    B_pos = np.array([[1, -1, 1, -1, 0, 0, 0, 0], 
                      [0, 0, 0, 0, 1, -1, 1, -1], 
                      [0, 0, 0, 0, 0, 0, 0, 0]])

    pos_ddot = (1/params["mass"]) * (Rot @ B_pos @ controls)
    x_ddot = pos_ddot[0]
    y_ddot = pos_ddot[1]
    z_ddot = pos_ddot[2]

    Omega = np.array([[0, -omega1, -omega2, -omega3],
                      [omega1, 0, omega3, -omega2],
                      [omega2, -omega3, 0, omega1],
                      [omega3, omega2, -omega1, 0]])
    
    quat = np.array([q0, q1, q2, q3])
    quat_dot = 0.5 * (Omega @ quat)
    q0_dot, q1_dot, q2_dot, q3_dot = quat_dot

    T_matrix = np.array([[0, 0, 0, 0, 0, 0, 0, 0],
                         [0, 0, 0, 0, 0, 0, 0, 0],
                         [params["dx"], -params["dx"], -params["dx"], params["dx"], params["dy"], -params["dy"], -params["dy"], params["dy"]]])
    
    omegas = np.array([omega1, omega2, omega3])

    omega_tilde = np.array([[0, -omega3, omega2],[omega3, 0, -omega1], [-omega2, omega1, 0]])

    omega_dot = np.linalg.inv(params["I"]) @ (T_matrix @ controls - omega_tilde @ params["I"] @ omegas)

    omega1_dot = omega_dot[0]
    omega2_dot = omega_dot[1]
    omega3_dot = omega_dot[2]

    dynamics = np.array([x_dot, y_dot, z_dot, 
                         x_ddot, y_ddot, z_ddot, 
                         q0_dot, q1_dot, q2_dot, q3_dot, 
                         omega1_dot, omega2_dot, omega3_dot])

    return dynamics

# RK4 integration method
def rk4_step(states, controls, dt, params):
    k1 = dynamics(states, controls, params)
    k2 = dynamics(states + 0.5 * dt * k1, controls, params)
    k3 = dynamics(states + 0.5 * dt * k2, controls, params)
    k4 = dynamics(states + dt * k3, controls, params)
    x_next = states + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    angular_rate = AngularRate(frequency=1.0/dt)
    #x_next[6:10] = angular_rate.update(states[6:10], states[10:13]) # Closed-Form quaternion update (https://ahrs.readthedocs.io/en/latest/filters/angular.html)
    x_next[6:10] = quaternion_update_np(states[6:10], states[10:13], dt)
    x_next[6:10] = x_next[6:10] / np.linalg.norm(x_next[6:10]) # Quaternion Normalization
    return x_next
