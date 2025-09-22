#!/usr/bin/env python3
# ddsm_serial_odom.py (subscriber mode)
# 从 /ddsm/left_rpm 和 /ddsm/right_rpm 读取 rpm（std_msgs/Float32），发布 /odom (nav_msgs/Odometry) 并广播 TF odom->base_link

import rospy
import threading
import math
import tf
from std_msgs.msg import Float32
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Quaternion

class DiffDriveOdomSubscriber:
    def __init__(self):
        rospy.init_node("ddsm_serial_odom", anonymous=False)

        # parameters (可通过 rosparam 覆盖)
        self.left_rpm_topic = rospy.get_param("~left_rpm_topic", "/ddsm/left_rpm")
        self.right_rpm_topic = rospy.get_param("~right_rpm_topic", "/ddsm/right_rpm")
        self.rpm_scale = float(rospy.get_param("~rpm_scale", 1.0))  # spd * rpm_scale -> rpm
        self.wheel_radius = float(rospy.get_param("~wheel_radius_m", 0.05))
        self.wheel_base = float(rospy.get_param("~wheel_base_m", 0.43))
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.base_frame = rospy.get_param("~base_frame", "base_link")
        self.publish_rate = float(rospy.get_param("~publish_rate", 50.0))
        self.rpm_timeout = float(rospy.get_param("~rpm_timeout", 10.0))  # 超过该秒数未更新则认为 rpm=0

        # internal state
        self.lock = threading.Lock()
        self.left_rpm = 0.0
        self.right_rpm = 0.0
        self.left_ts = None
        self.right_ts = None

        # pose
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        # publishers
        self.odom_pub = rospy.Publisher("/odom", Odometry, queue_size=10)

        # TF broadcaster
        self.tf_broadcaster = tf.TransformBroadcaster()

        # subscribers
        rospy.Subscriber(self.left_rpm_topic, Float32, self.cb_left_rpm, queue_size=5)
        rospy.Subscriber(self.right_rpm_topic, Float32, self.cb_right_rpm, queue_size=5)

        rospy.loginfo("diff_drive_odom (subscriber mode) started. left_topic=%s right_topic=%s",
                      self.left_rpm_topic, self.right_rpm_topic)

        self.loop()

    def cb_left_rpm(self, msg):
        with self.lock:
            self.left_rpm = float(msg.data) * self.rpm_scale
            self.left_ts = rospy.Time.now()

    def cb_right_rpm(self, msg):
        with self.lock:
            self.right_rpm = float(msg.data) * self.rpm_scale
            self.right_ts = rospy.Time.now()

    def safe_covariance(self, cov_list, min_val=1e-6):
        # cov_list: 长度36的list
        safe = list(cov_list)
        for i in [0, 7, 35]:  # 常用的 x,y,yaw 对角索引（要根据你如何填矩阵调整）
            if not (isinstance(safe[i], float) or isinstance(safe[i], int)):
                safe[i] = float(min_val)
            elif safe[i] <= min_val or (safe[i] != safe[i]):  # <=min or NaN
                safe[i] = float(min_val)
        return safe

    def loop(self):
        rate = rospy.Rate(self.publish_rate)
        last_time = rospy.Time.now()
        while not rospy.is_shutdown():
            now = rospy.Time.now()
            dt = (now - last_time).to_sec()
            if dt <= 0.0:
                rate.sleep()
                continue

            with self.lock:
                # if timeout exceeded, treat as zero rpm
                left_rpm = self.left_rpm
                right_rpm = self.right_rpm
                if self.left_ts is None or (now - self.left_ts).to_sec() > self.rpm_timeout:
                    left_rpm = 0.0
                if self.right_ts is None or (now - self.right_ts).to_sec() > self.rpm_timeout:
                    right_rpm = 0.0

            # rpm -> rad/s
            left_omega = left_rpm * 2.0 * math.pi / 60.0
            right_omega = right_rpm * 2.0 * math.pi / 60.0

            # linear velocities of each wheel
            v_l = left_omega * self.wheel_radius
            v_r = right_omega * self.wheel_radius

            # differential kinematics
            v = (v_r + v_l) / 2.0
            omega = (v_r - v_l) / self.wheel_base

            # integrate pose
            if abs(omega) < 1e-6:
                dx = v * math.cos(self.yaw) * dt
                dy = v * math.sin(self.yaw) * dt
                dtheta = 0.0
            else:
                R = v / omega if abs(omega) > 1e-6 else 0.0
                dtheta = omega * dt
                dx = R * (math.sin(self.yaw + dtheta) - math.sin(self.yaw))
                dy = -R * (math.cos(self.yaw + dtheta) - math.cos(self.yaw))

            self.x += dx
            self.y += dy
            self.yaw += dtheta
            self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))

            # publish odom
            odom = Odometry()
            odom.header.stamp = now
            odom.header.frame_id = self.odom_frame
            odom.child_frame_id = self.base_frame

            odom.pose.pose.position.x = self.x
            odom.pose.pose.position.y = self.y
            odom.pose.pose.position.z = 0.0
            q = tf.transformations.quaternion_from_euler(0, 0, self.yaw)
            odom.pose.pose.orientation = Quaternion(*q)

            # simple covariance (tune as needed)
            cov = [0.0]*36
            cov[0] = 0.01
            cov[7] = 0.01
            cov[35] = 0.05
            odom.pose.covariance = self.safe_covariance(cov, min_val=1e-4)

            odom.twist.twist.linear.x = v
            odom.twist.twist.angular.z = omega
            twist_cov = [0.0]*36
            twist_cov[0] = 0.1
            twist_cov[35] = 0.1
            odom.twist.covariance = self.safe_covariance(twist_cov, min_val=1e-4)

            self.odom_pub.publish(odom)

            # publish tf odom -> base_link
            self.tf_broadcaster.sendTransform(
                (self.x, self.y, 0.0),
                q,
                now,
                self.base_frame,
                self.odom_frame
            )

            last_time = now
            rate.sleep()


if __name__ == "__main__":
    try:
        DiffDriveOdomSubscriber()
    except rospy.ROSInterruptException:
        pass
