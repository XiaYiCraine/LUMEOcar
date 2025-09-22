#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import rospy
from std_msgs.msg import Float32MultiArray
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import csv
import math
import threading
import bisect
import numpy as np

DEFAULT_START_LAT = 30.523470
DEFAULT_START_LON = 120.726784
EARTH_RADIUS = 6378.137  # km
DEFAULT_ARROW_STEP = 10
DEFAULT_ARROW_LEN = None   # None -> auto by data extent
DEFAULT_IMU_TOL = 0.5

# dynamic EKF data
x_data, y_data, yaw_data = [], [], []
data_lock = threading.Lock()

# static gps + imu-derived headings
gps_xs, gps_ys, gps_yaws = [], [], []

def rad(deg: float) -> float:
    return math.radians(deg)

def latlon_to_xy(start_latitude, start_longitude, lat, lon):
    radLat1 = rad(start_latitude)
    radLong1 = rad(start_longitude)
    radLat2 = rad(lat)
    radLong2 = rad(lon)

    delta_lat = radLat2 - radLat1
    delta_long = 0
    if delta_lat > 0:
        x = -2 * math.asin(math.sqrt(math.pow(math.sin(delta_lat/2), 2) +
                                     math.cos(radLat1) * math.cos(radLat2) *
                                     math.pow(math.sin(delta_long/2), 2)))
    else:
        x = 2 * math.asin(math.sqrt(math.pow(math.sin(delta_lat/2), 2) +
                                    math.cos(radLat1) * math.cos(radLat2) *
                                    math.pow(math.sin(delta_long/2), 2)))
    x = x * EARTH_RADIUS * 1000.0

    delta_lat = 0
    delta_long = radLong2 - radLong1
    if delta_long > 0:
        y = 2 * math.asin(math.sqrt(math.pow(math.sin(delta_lat/2), 2) +
                                    math.cos(radLat2) * math.cos(radLat2) *
                                    math.pow(math.sin(delta_long/2), 2)))
    else:
        y = -2 * math.asin(math.sqrt(math.pow(math.sin(delta_lat/2), 2) +
                                     math.cos(radLat2) * math.cos(radLat2) *
                                     math.pow(math.sin(delta_long/2), 2)))
    y = y * EARTH_RADIUS * 1000.0

    return x, y

def euler_from_quat_xyzw(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

def load_gps_and_match_imu(gps_path, imu_path, start_lat, start_lon, imu_tol=DEFAULT_IMU_TOL):
    imu_times = []
    imu_yaws = []
    try:
        with open(imu_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if len(row) < 5:
                    continue
                stamp = float(row[0])
                qx = float(row[1]); qy = float(row[2]); qz = float(row[3]); qw = float(row[4])
                _, _, yaw = euler_from_quat_xyzw(qx, qy, qz, qw)
                imu_times.append(stamp)
                imu_yaws.append(yaw)
    except Exception as e:
        rospy.logwarn("Failed to load imu csv '%s': %s", imu_path, e)

    xs, ys, yaws = [], [], []
    try:
        with open(gps_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if len(row) < 3:
                    continue
                stamp = float(row[0])
                lat = float(row[1]); lon = float(row[2])
                x, y = latlon_to_xy(start_lat, start_lon, lat, lon)
                matched_yaw = None
                if imu_times:
                    idx = bisect.bisect_left(imu_times, stamp)
                    cand = []
                    if idx > 0:
                        cand.append(idx-1)
                    if idx < len(imu_times):
                        cand.append(idx)
                    best_idx, best_dt = None, float('inf')
                    for ci in cand:
                        dt = abs(imu_times[ci] - stamp)
                        if dt < best_dt:
                            best_dt = dt
                            best_idx = ci
                    if best_dt <= imu_tol:
                        matched_yaw = imu_yaws[best_idx]
                xs.append(x); ys.append(y); yaws.append(matched_yaw)
    except Exception as e:
        rospy.logwarn("Failed to load gps csv '%s': %s", gps_path, e)

    return xs, ys, yaws

def self_pos_callback(msg: Float32MultiArray):
    global x_data, y_data, yaw_data
    try:
        x = float(msg.data[0]); y = float(msg.data[1]); yaw = float(msg.data[2])
    except Exception as e:
        rospy.logwarn("Invalid self_position message: %s", e); return
    with data_lock:
        x_data.append(x); y_data.append(y); yaw_data.append(yaw)

def animate(i, arrow_step, arrow_len):
    plt.cla()
    plt.title("EKF vs GPS+IMU (raw) Trajectories")
    plt.xlabel("X [m]"); plt.ylabel("Y [m]"); plt.grid(True)

    if gps_xs and gps_ys:
        plt.plot(gps_xs, gps_ys, color='green', linestyle='--', marker='.', markersize=3, label='GPS raw')

        # prepare arrays for quiver
        idxs = list(range(0, len(gps_xs), arrow_step))
        gx = np.array([gps_xs[i] for i in idxs])
        gy = np.array([gps_ys[i] for i in idxs])
        gu = []
        gv = []
        for i in idxs:
            yaw = gps_yaws[i]
            if yaw is None:
                gu.append(0.0); gv.append(0.0)
            else:
                gu.append(arrow_len * math.cos(yaw))
                gv.append(arrow_len * math.sin(yaw))
        gu = np.array(gu); gv = np.array(gv)
        # draw quiver (GPS headings)
        if gu.any() or gv.any():
            plt.quiver(gx, gy, gu, gv, color='green', angles='xy', scale_units='xy', scale=1, width=0.004)

    with data_lock:
        xs = list(x_data); ys = list(y_data); ysaw = list(yaw_data)

    if len(xs) > 0:
        plt.plot(xs, ys, 'b-', linewidth=2, label='EKF trajectory')
        lx, ly, lyaw = xs[-1], ys[-1], ysaw[-1]
        dx = arrow_len * math.cos(lyaw); dy = arrow_len * math.sin(lyaw)
        plt.quiver([lx], [ly], [dx], [dy], color='r', angles='xy', scale_units='xy', scale=1, width=0.008)

    plt.legend(); plt.axis('equal')

def main():
    rospy.init_node('ekf_gps_imu_visualizer_fix', anonymous=True)
    gps_file = rospy.get_param('~gps_file', 'gps.csv')
    imu_file = rospy.get_param('~imu_file', 'imu.csv')
    start_lat = rospy.get_param('~start_latitude', DEFAULT_START_LAT)
    start_lon = rospy.get_param('~start_longitude', DEFAULT_START_LON)
    arrow_step = rospy.get_param('~arrow_step', DEFAULT_ARROW_STEP)
    arrow_len_param = rospy.get_param('~arrow_len', DEFAULT_ARROW_LEN)
    imu_tol = rospy.get_param('~imu_time_tolerance', DEFAULT_IMU_TOL)

    rospy.loginfo("Loading GPS (%s) and IMU (%s). start_lat=%s start_lon=%s", gps_file, imu_file, start_lat, start_lon)
    global gps_xs, gps_ys, gps_yaws
    gps_xs, gps_ys, gps_yaws = load_gps_and_match_imu(gps_file, imu_file, start_lat, start_lon, imu_tol)
    rospy.loginfo("Loaded %d GPS pts, %d IMU-associated headings", len(gps_xs), sum(1 for y in gps_yaws if y is not None))

    # auto arrow_len if not provided
    global_arrow_len = arrow_len_param
    if global_arrow_len is None:
        if gps_xs and gps_ys:
            ext_x = max(gps_xs) - min(gps_xs)
            ext_y = max(gps_ys) - min(gps_ys)
            diag = math.hypot(ext_x, ext_y)
            global_arrow_len = max(0.5, diag * 0.02)  # 2% of diag or at least 0.5m
        else:
            global_arrow_len = 0.6

    rospy.Subscriber('self_position', Float32MultiArray, self_pos_callback)

    fig = plt.figure(figsize=(9,9))
    ani = animation.FuncAnimation(fig, lambda i: animate(i, arrow_step, global_arrow_len),
                                  interval=300, cache_frame_data=False)
    plt.show()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
