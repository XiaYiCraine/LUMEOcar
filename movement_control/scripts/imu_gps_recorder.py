#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROS node to record IMU and GPS messages into CSV files.
- Subscribes: /imu/data (sensor_msgs/Imu), /gps/fix (sensor_msgs/NavSatFix)
- Saves: imu.csv, gps.csv in current folder

"""

import rospy
import csv
import os
from sensor_msgs.msg import Imu, NavSatFix

class ImuGpsRecorder:
    def __init__(self):
        # output file path
        self.imu_file = open("imu.csv", "w")
        self.gps_file = open("gps.csv", "w")

        # CSV writers
        self.imu_writer = csv.writer(self.imu_file)
        self.gps_writer = csv.writer(self.gps_file)

        # write headers
        self.imu_writer.writerow([
            "stamp",
            "ori_x","ori_y","ori_z","ori_w",
            "ang_x","ang_y","ang_z",
            "lin_x","lin_y","lin_z"
        ])
        self.gps_writer.writerow([
            "stamp",
            "latitude","longitude","altitude",
            "pos_cov_xx","pos_cov_yy","pos_cov_zz"
        ])

        # subscribers
        rospy.Subscriber("/imu", Imu, self.imu_callback)
        rospy.Subscriber("/fix", NavSatFix, self.gps_callback)

        rospy.loginfo("ImuGpsRecorder started. Saving imu.csv and gps.csv ...")

    def imu_callback(self, msg: Imu):
        t = msg.header.stamp.to_sec()
        self.imu_writer.writerow([
            "%.6f" % t,
            msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w,
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z,
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z
        ])

    def gps_callback(self, msg: NavSatFix):
        t = msg.header.stamp.to_sec()
        cov = msg.position_covariance
        self.gps_writer.writerow([
            "%.6f" % t,
            msg.latitude, msg.longitude, msg.altitude,
            cov[0], cov[4], cov[8]   # diag covariance
        ])

    def spin(self):
        rospy.spin()
        # when node exits, close files
        self.imu_file.close()
        self.gps_file.close()

if __name__ == "__main__":
    rospy.init_node("imu_gps_recorder")
    node = ImuGpsRecorder()
    node.spin()