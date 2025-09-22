#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROS node to replay recorded IMU and GPS data from CSV.
- Publishes: /imu/data (sensor_msgs/Imu), /gps/fix (sensor_msgs/NavSatFix)
- Input: imu.csv, gps.csv (same format as recorded by imu_gps_recorder.py)

Author: ChatGPT
"""

import rospy
import csv
import time
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from std_msgs.msg import Header

class ImuGpsPlayer:
    def __init__(self, imu_file="imu.csv", gps_file="gps.csv"):
        # load data into memory
        self.imu_data = self.load_csv(imu_file)
        self.gps_data = self.load_csv(gps_file)

        self.imu_pub = rospy.Publisher("/imu", Imu, queue_size=2)
        self.gps_pub = rospy.Publisher("/fix", NavSatFix, queue_size=2)

        # align start times
        self.start_time = rospy.Time.now().to_sec()
        self.start_stamp = min(self.imu_data[0][0], self.gps_data[0][0])

        rospy.loginfo("ImuGpsPlayer loaded %d imu and %d gps samples",
                      len(self.imu_data), len(self.gps_data))

    def load_csv(self, path):
        rows = []
        with open(path, "r") as f:
            reader = csv.reader(f)
            header = next(reader)  # skip header
            for row in reader:
                rows.append([float(x) for x in row])
        return rows

    def play(self):
        imu_idx, gps_idx = 0, 0
        rate = rospy.Rate(200)  # high freq, actual timing from CSV
        while not rospy.is_shutdown():
            now = rospy.Time.now().to_sec()
            elapsed = now - self.start_time
            target_stamp = self.start_stamp + elapsed

            # publish imu if time
            while imu_idx < len(self.imu_data) and self.imu_data[imu_idx][0] <= target_stamp:
                row = self.imu_data[imu_idx]
                msg = Imu()
                msg.header = Header(stamp=rospy.Time.from_sec(row[0] - self.start_stamp + self.start_time),
                                    frame_id="imu_link")
                msg.orientation.x = row[1]; msg.orientation.y = row[2]
                msg.orientation.z = row[3]; msg.orientation.w = row[4]
                msg.angular_velocity.x = row[5]; msg.angular_velocity.y = row[6]; msg.angular_velocity.z = row[7]
                msg.linear_acceleration.x = row[8]; msg.linear_acceleration.y = row[9]; msg.linear_acceleration.z = row[10]
                self.imu_pub.publish(msg)
                imu_idx += 1

            # publish gps if time
            while gps_idx < len(self.gps_data) and self.gps_data[gps_idx][0] <= target_stamp:
                row = self.gps_data[gps_idx]
                msg = NavSatFix()
                msg.header = Header(stamp=rospy.Time.from_sec(row[0] - self.start_stamp + self.start_time),
                                    frame_id="gps_link")
                msg.status.status = NavSatStatus.STATUS_FIX
                msg.status.service = NavSatStatus.SERVICE_GPS
                msg.latitude = row[1]; msg.longitude = row[2]; msg.altitude = row[3]
                msg.position_covariance = [row[4],0,0, 0,row[5],0, 0,0,row[6]]
                msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
                self.gps_pub.publish(msg)
                gps_idx += 1

            if imu_idx >= len(self.imu_data) and gps_idx >= len(self.gps_data):
                rospy.loginfo("Replay finished.")
                break

            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("imu_gps_player")
    imu_file = rospy.get_param("~imu_file", "imu.csv")
    gps_file = rospy.get_param("~gps_file", "gps.csv")
    player = ImuGpsPlayer(imu_file, gps_file)
    player.play()