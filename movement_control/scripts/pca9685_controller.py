#!/usr/bin/env python3
import rospy
from adafruit_servokit import ServoKit
import time

def move_servos():
    rospy.init_node("pca9685_servo_controller", anonymous=True)

    # 16通道，地址默认0x40
    kit = ServoKit(channels=16)

    # 设置频率 (50Hz, 舵机标准频率)
    kit.frequency = 50

    # 控制两个舵机 (通道0 和 1)
    servo_channels = [15]

    rate = rospy.Rate(0.5)  # 每2秒执行一次
    kit.servo[14].angle = 80
    kit.servo[15].angle = 90
    
    '''for angle in range(100, 30, -10):
        for ch in servo_channels:
            kit.servo[ch].angle = angle
        time.sleep(0.05)
    while not rospy.is_shutdown():
        rospy.loginfo("Moving servos from 0° to 180°")

        for angle in range(30, 181, 10):
            for ch in servo_channels:
                kit.servo[ch].angle = angle
            time.sleep(0.05)

        rospy.loginfo("Moving servos from 180° to 0°")
        for angle in range(180, 29, -10):
            for ch in servo_channels:
                kit.servo[ch].angle = angle
            time.sleep(0.05)

        rate.sleep()
    kit.servo[servo_channels[0]].angle = 105'''

if __name__ == "__main__":
    try:
        move_servos()
    except rospy.ROSInterruptException:
        pass
