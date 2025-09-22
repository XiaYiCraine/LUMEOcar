#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations
import rospy
import math
from sensor_msgs.msg import Imu
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Float32MultiArray
from scipy.linalg import block_diag
import numpy as np
from dataclasses import dataclass

# ---------- Quaternion utilities ----------

def q_normalize(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    # ensure scalar w is last (xyzw) and positive to avoid double cover jumps (optional)
    if q[3] < 0:
        q = -q
    return q

def q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1,y1,z1,w1 = q1
    x2,y2,z2,w2 = q2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    return np.array([x,y,z,w])

def q_conj(q: np.ndarray) -> np.ndarray:
    x,y,z,w = q
    return np.array([-x,-y,-z,w])

def so3_hat(v: np.ndarray) -> np.ndarray:
    x,y,z = v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])

def so3_exp(phi: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(phi)
    if theta < 1e-12:
        # First-order
        return np.array([0.5*phi[0], 0.5*phi[1], 0.5*phi[2], 1.0])
    axis = phi/theta
    s = np.sin(0.5*theta)
    c = np.cos(0.5*theta)
    return np.array([axis[0]*s, axis[1]*s, axis[2]*s, c])

def R_from_q(q: np.ndarray) -> np.ndarray:
    x,y,z,w = q
    xx, yy, zz = x*x, y*y, z*z
    ww = w*w
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    # world-from-body rotation
    return np.array([
        [ww+xx-yy-zz, 2*(xy-wz),   2*(xz+wy)],
        [2*(xy+wz),   ww-xx+yy-zz, 2*(yz-wx)],
        [2*(xz-wy),   2*(yz+wx),   ww-xx-yy+zz]
    ])

def euler_from_quat(q: np.ndarray) -> np.ndarray:
    """
    Convert quaternion (x,y,z,w) to Euler angles [roll, pitch, yaw] in radians.
    Convention: intrinsic rotations Z (yaw), Y (pitch), X (roll).
    """
    x, y, z, w = q
    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (w*x + y*z)
    cosr_cosp = 1.0 - 2.0 * (x*x + y*y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0 * (w*y - z*x)
    if abs(sinp) >= 1:
        pitch = np.pi/2 * np.sign(sinp)  # use 90° if out of range
    else:
        pitch = np.arcsin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (w*z + x*y)
    cosy_cosp = 1.0 - 2.0 * (y*y + z*z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw])

# ---------- Filter types ----------

@dataclass
class ESEKFParams:
    # continuous-time noise std (per sqrt(sec))
    gyro_noise: float = 1.5e-2      # rad/s/√Hz
    accel_noise: float = 2.0e-1     # m/s^2/√Hz
    gyro_bias_noise: float = 5e-4   # rad/s^2/√Hz (bias RW)
    accel_bias_noise: float = 2e-2  # m/s^3/√Hz (bias RW)

    # GPS measurement noise std (position)
    gps_noise_xy: float = 2.5       # m
    gps_noise_z: float = 3.0        # m

    # initial sigmas
    init_pos_sigma: float = 5.0
    init_vel_sigma: float = 1.0
    init_att_sigma_deg: float = 5.0
    init_bg_sigma: float = 1.7e-2
    init_ba_sigma: float = 5e-2

class IMUGPS_ESEKF:
    def __init__(self, params: ESEKFParams = ESEKFParams()):
        self.prm = params
        # nominal state
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.q = np.array([0,0,0,1.0])  # body->world
        self.bg = np.zeros(3)
        self.ba = np.zeros(3)
        self.g = np.array([0,0,-9.81])  # ENU gravity

        # error-state covariance 15x15
        self.P = np.zeros((15,15))
        self._init_cov()

        self.t_prev = None
        self.initialized = False

    def _init_cov(self):
        prm = self.prm
        att = np.deg2rad(prm.init_att_sigma_deg)
        sig = np.array([
            att, att, att,                # dtheta
            prm.init_vel_sigma, prm.init_vel_sigma, prm.init_vel_sigma,
            prm.init_pos_sigma, prm.init_pos_sigma, prm.init_pos_sigma,
            prm.init_bg_sigma, prm.init_bg_sigma, prm.init_bg_sigma,
            prm.init_ba_sigma, prm.init_ba_sigma, prm.init_ba_sigma
        ])
        self.P = np.diag(sig**2)

    # ----------- Public API -----------
    def process_imu(self, imu_msg: dict):
        t = float(imu_msg.get('stamp', 0.0))
        if not self.initialized:
            self._try_bootstrap(imu_msg)
            self.t_prev = t
            return self.state()
        if self.t_prev is None:
            self.t_prev = t
            return self.state()
        dt = max(1e-6, t - self.t_prev)
        self.t_prev = t
        # read IMU
        omg = np.array([imu_msg['angular_velocity'][k] for k in ('x','y','z')])
        acc = np.array([imu_msg['linear_acceleration'][k] for k in ('x','y','z')])
        self._predict(omg, acc, dt)
        return self.state()

    def process_gps(self, gps_msg: dict):
        z = np.array([gps_msg['position'][k] for k in ('x','y','z')])
        Rm = np.diag([self.prm.gps_noise_xy**2, self.prm.gps_noise_xy**2, self.prm.gps_noise_z**2])
        self._update_pos(z, Rm)
        return self.state()

    def state(self):
        return {
            'p': self.p.copy(),
            'v': self.v.copy(),
            'q': self.q.copy(),  # xyzw
            'bg': self.bg.copy(),
            'ba': self.ba.copy(),
            'P': self.P.copy(),
        }

    # ----------- Internals -----------
    def _try_bootstrap(self, imu_msg: dict):
        # If orientation provided, use it to set q, else keep identity and wait for motion to align.
        ori = imu_msg.get('orientation', None)
        if ori is not None:
            q = np.array([ori['x'], ori['y'], ori['z'], ori['w']], dtype=float)
            if np.linalg.norm(q) > 0:
                self.q = q_normalize(q)
        # Estimate initial accel bias from average if near static; here single-shot, so 0.
        self.initialized = True

    def _predict(self, omega_meas: np.ndarray, acc_meas: np.ndarray, dt: float):
        # Nominal propagation
        omg = omega_meas - self.bg
        acc_b = acc_meas - self.ba
        d_q = so3_exp(omg * dt)
        self.q = q_normalize(q_mul(self.q, d_q))
        Rwb = R_from_q(self.q)
        a_w = Rwb @ acc_b + self.g
        self.p = self.p + self.v*dt + 0.5*a_w*(dt**2)
        self.v = self.v + a_w*dt

        # Error-state Jacobians (continuous)
        F = np.zeros((15,15))
        G = np.zeros((15,12))
        # indices: [0:3] dtheta, [3:6] dv, [6:9] dp, [9:12] dbg, [12:15] dba
        F[0:3,0:3] = -so3_hat(omg)
        F[0:3,9:12] = -np.eye(3)

        F[3:6,0:3] = - Rwb @ so3_hat(acc_b)
        F[3:6,12:15] = - Rwb

        F[6:9,3:6] = np.eye(3)
        # bias random walks have zero dynamics

        # Noise coupling: n_g, n_a, n_bg, n_ba
        G[0:3,0:3] = -np.eye(3)           # gyro noise to dtheta
        G[3:6,3:6] = -Rwb                 # accel noise to dv
        G[9:12,6:9] = np.eye(3)           # gyro bias RW
        G[12:15,9:12] = np.eye(3)         # accel bias RW

        # Continuous noise covariance
        prm = self.prm
        Qc = np.diag([
            prm.gyro_noise**2, prm.gyro_noise**2, prm.gyro_noise**2,
            prm.accel_noise**2, prm.accel_noise**2, prm.accel_noise**2,
            prm.gyro_bias_noise**2, prm.gyro_bias_noise**2, prm.gyro_bias_noise**2,
            prm.accel_bias_noise**2, prm.accel_bias_noise**2, prm.accel_bias_noise**2,
        ])

        # Discretize (first-order)
        Phi = np.eye(15) + F*dt
        Qd = G @ Qc @ G.T * dt
        self.P = Phi @ self.P @ Phi.T + Qd

    def _update_pos(self, z: np.ndarray, Rm: np.ndarray):
        # Measurement: h(x) = p
        H = np.zeros((3,15))
        H[:,6:9] = np.eye(3)
        y = z - self.p
        S = H @ self.P @ H.T + Rm
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        self._inject(dx)
        I = np.eye(15)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ Rm @ K.T

    def _inject(self, dx: np.ndarray):
        dtheta = dx[0:3]
        dv = dx[3:6]
        dp = dx[6:9]
        dbg = dx[9:12]
        dba = dx[12:15]
        # correct nominal
        self.q = q_normalize(q_mul(self.q, so3_exp(dtheta)))
        self.v = self.v + dv
        self.p = self.p + dp
        self.bg = self.bg + dbg
        self.ba = self.ba + dba
        # reset error-state
        self._reset_covariance(dtheta)

    def _reset_covariance(self, dtheta: np.ndarray):
        # Cov reset via first-order right Jacobian of SO(3)
        # For small dtheta, J ~ I - 0.5*hat(dtheta)
        J = np.eye(3) - 0.5*so3_hat(dtheta)
        T = np.eye(15)
        T[0:3,0:3] = J
        self.P = T @ self.P @ T.T

start_latitude = 30.523470
start_longitude = 120.726784

EARTH_RADIUS = 6378.137 #地球半径

received_q = [0.0,0.0,0.0,1.0]  # 初始方向，单位四元数

imu_acc_sum = np.array([0.0,0.0,0.0])
imu_count = 0
accel_sign = 1.0    # +1 or -1 (will be set by detection)
accel_scale = 1.0   # scale factor (default 1), in case sensor scale differs

ekf = None

def rad(d):
	return d * 3.1415926 / 180.0

def GPSCallback(msg):
    global imu_count,imu_acc_sum,start_latitude,start_longitude,EARTH_RADIUS,ekf,received_q

    if imu_count < 11:
        rospy.loginfo("waiting for imu calibration...")
        return
    radLat1 = rad(start_latitude)
    radLong1 = rad(start_longitude)
    radLat2 = rad(msg.latitude)
    radLong2 = rad(msg.longitude)
    #计算x
    delta_lat = radLat2 - radLat1
    delta_long = 0
    if delta_lat > 0:
        x = -2*math.asin(math.sqrt(math.pow(math.sin( delta_lat/2 ),2) + math.cos( radLat1 )*math.cos( radLat2)*math.pow( math.sin( delta_long/2 ),2 )))
    else:
        x = 2*math.asin( math.sqrt( math.pow( math.sin( delta_lat/2 ),2) + math.cos( radLat1 )*math.cos( radLat2)*math.pow( math.sin( delta_long/2 ),2 )))
    x = x*EARTH_RADIUS*1000

    #计算y
    delta_lat = 0
    delta_long = radLong2  - radLong1
    if delta_long>0:
        y = 2*math.asin( math.sqrt( math.pow( math.sin( delta_lat/2 ),2) + math.cos( radLat2 )*math.cos( radLat2)*math.pow( math.sin( delta_long/2 ),2)))
    else:
        y = -2*math.asin(math.sqrt( math.pow( math.sin( delta_lat/2 ),2) + math.cos( radLat2 )*math.cos( radLat2)*math.pow( math.sin( delta_long/2 ),2)))
    y = y*EARTH_RADIUS*1000
    if ekf is None:  
        # 创建EKF实例
        ekf = IMUGPS_ESEKF()
        ekf.p = np.array([x, y, 0])
        # use last received IMU orientation (if available) as initial attitude
        try:
            ekf.q = q_normalize(np.array(received_q, dtype=float))
        except Exception:
            ekf.q = np.array([0.0, 0.0, 0.0, 1.0])
        # expected body gravity:
        Rwb = R_from_q(ekf.q)   # world-from-body
        expected_body_g = Rwb.T.dot(ekf.g)

        # Decide whether to invert imu_acc_sum (or scale) to match expected_body_g
        # Approach: choose sign and scale that minimize L2 error between corrected measurement and expected
        # try direct, try sign-flipped
        direct_err = np.linalg.norm(imu_acc_sum - expected_body_g)
        flipped_err = np.linalg.norm(-imu_acc_sum - expected_body_g)

        if flipped_err < direct_err:
            # imu_acc_sum likely has opposite sign -> flip
            accel_sign = -1.0
            rospy.loginfo("Accel sign flipped (detected). direct_err=%.3f flipped_err=%.3f",
                            direct_err, flipped_err)
        else:
            accel_sign = 1.0
            rospy.loginfo("Accel sign normal. direct_err=%.3f flipped_err=%.3f",
                            direct_err, flipped_err)

        # Optionally compute a small scale factor (if sensor magnitude differs), here simple ratio of norms:
        mag_meas = np.linalg.norm(accel_sign * imu_acc_sum)
        mag_exp = np.linalg.norm(expected_body_g)
        if mag_exp > 0.1:
            accel_scale = mag_exp / (mag_meas + 1e-12)
        else:
            accel_scale = 1.0

        # form corrected imu_acc_sum
        measured_corr = accel_sign * accel_scale * imu_acc_sum

        # estimate accel bias: ba = measured_corrected - expected_body_g
        ekf.ba = measured_corr - expected_body_g
        rospy.loginfo("Estimated initial accel bias ba=%s (sign=%s scale=%.3f)", ekf.ba, accel_sign, accel_scale)
    gps = {
        'stamp': msg.header.stamp.to_sec(),
        'position': {'x': x, 'y': y, 'z': 0.0}  # 假设高度为0
    }
    ekf.process_gps(gps)

def quat_from_yaw(yaw_rad):
    # returns [x,y,z,w] for rotation around Z by yaw_rad (body->body_rotated)
    s = math.sin(yaw_rad/2.0)
    c = math.cos(yaw_rad/2.0)
    return np.array([0.0, 0.0, s, c], dtype=float)

def R_from_q(q):
    # q = [x,y,z,w] -> rotation matrix (world <- body)
    x,y,z,w = q
    xx, yy, zz = x*x, y*y, z*z
    ww = w*w
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    return np.array([
        [ww+xx-yy-zz, 2*(xy-wz),   2*(xz+wy)],
        [2*(xy+wz),   ww-xx+yy-zz, 2*(yz-wx)],
        [2*(xz-wy),   2*(yz+wx),   ww-xx-yy+zz]
    ])

def q_normalize(q):
    q = np.array(q, dtype=float)
    q = q / np.linalg.norm(q)
    # optionally keep w >= 0 to avoid sign flip
    if q[3] < 0:
        q = -q
    return q

def q_mul(q1, q2):
    # q: [x,y,z,w]
    x1,y1,z1,w1 = q1
    x2,y2,z2,w2 = q2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    return np.array([x,y,z,w])

def ImuCallback(msg):
    global ekf,imu_count,imu_acc_sum,received_q
    yaw_offset = -0.94  # 示例：我们之前计算出的 mean (gps - imu)
    q_fix = quat_from_yaw(yaw_offset)
    R_fix = R_from_q(q_fix)

    # 1) 取出原始IMU四元数与向量
    q_in = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w], dtype=float)
    ang = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], dtype=float)
    acc = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z], dtype=float)

    q_corr = q_mul(q_in, q_fix)
    q_corr = q_normalize(q_corr)
    received_q = q_corr
    ang_corr = R_fix.dot(ang)
    acc_corr = R_fix.dot(acc)
    if imu_count < 10:
        imu_acc_sum += np.array([msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z])
        imu_count += 1
    elif imu_count == 10:
        imu_acc_sum = imu_acc_sum/10
        imu_count += 1
        rospy.loginfo("imu calibrated...")
    else:
        if ekf is None:
            return
        imu = {
            'stamp': msg.header.stamp.to_sec(),
            'orientation': {'x': float(q_corr[0]), 'y': float(q_corr[1]), 'z': float(q_corr[2]), 'w': float(q_corr[3])},
            'angular_velocity': {'x': float(ang_corr[0]), 'y': float(ang_corr[1]), 'z': float(ang_corr[2])},
            'linear_acceleration': {'x': float(acc_corr[0]), 'y': float(acc_corr[1]), 'z': float(acc_corr[2])},
        }
        ekf.process_imu(imu)

if __name__ == "__main__":
    rospy.init_node('caculated_pos', anonymous=True)
    
    # 创建订阅者，订阅'chatter'话题
    # 当有新消息时调用callback函数
    rospy.Subscriber('imu', Imu, ImuCallback, queue_size = 2)
    rospy.Subscriber('fix', NavSatFix, GPSCallback, queue_size = 2)
    pub = rospy.Publisher('self_position', Float32MultiArray, queue_size =1 )
    rospy.loginfo("caculated_pos start...")
    
    while not rospy.is_shutdown():
        if ekf == None:
            continue
        # 创建消息对象
        msg = Float32MultiArray()
        _, _, yaw = euler_from_quat(ekf.q)
        msg.data = [ekf.p[0], ekf.p[1], yaw]
        
        # 发布消息
        pub.publish(msg)
        # 保持节点运行，直到被关闭
        
        rospy.sleep(0.5)