#!/usr/bin/env python3
import rospy
import math
from std_msgs.msg import Float32MultiArray

self_x = 0
self_y = 0

def main():
    rospy.init_node('set_points', anonymous=True)
    rospy.Subscriber('self_position', Float32MultiArray, poscallback, queue_size = 1)
    rospy.spin()

def poscallback(msg):
    global self_x,self_y
    if self_x == 0 and self_y == 0:
        self_x = msg.data[0]
        self_y = msg.data[1]
        save_point([self_x,self_y],first_point=True)
    elif distance([msg.data[0],msg.data[1]],[self_x,self_y]) > 4:
        self_x = msg.data[0]
        self_y = msg.data[1]
        save_point([self_x,self_y])

def distance(p1, p2):
    """计算两点之间的欧氏距离"""
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

def save_point(point, filename="points.txt", first_point=False):
    """保存单个点到文件"""
    mode = 'w' if first_point else 'a'
    with open(filename, mode) as f:
        f.write(f"{point[0]} {point[1]}\n")
    print(f"保存点: ({point[0]}, {point[1]})")


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        rospy.loginfo("test节点已关闭")