#!/usr/bin/env python3
import rospy
import math
from std_msgs.msg import Float32MultiArray

self_x = 0
self_y = 0

def main():
    global self_x,self_y

    path = [[10.0,-3]]
    #dongmeng to 3hao

    current_node = path.pop(0)
    rospy.init_node('global_planner', anonymous=True)
    rospy.Subscriber('self_position', Float32MultiArray, poscallback, queue_size = 1)
    pub = rospy.Publisher('target_position', Float32MultiArray, queue_size=1)

    while not rospy.is_shutdown():
        # 创建消息对象
        msg = Float32MultiArray()
        if math.dist([self_x,self_y],[current_node[0],current_node[1]]) < 2 and len(path) > 0:
            current_node = path.pop(0)
        msg.data = current_node
        pub.publish(msg)
        rospy.sleep(0.1)

def poscallback(msg):
    global self_x,self_y
    self_x = msg.data[0]
    self_y = msg.data[1]


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        rospy.loginfo("test节点已关闭")