#!/usr/bin/env python3
import rospy
from std_msgs.msg import Float32MultiArray

def main():
    rospy.init_node('test', anonymous=True)
    
    pub = rospy.Publisher('target_position', Float32MultiArray, queue_size=10)

    while not rospy.is_shutdown():
        # 创建消息对象
        msg = Float32MultiArray()
        # 将两个浮点数添加到消息的 data 数组中
        msg.data = [3.5, 4.5]
        
        # 发布消息
        pub.publish(msg)
        rospy.sleep(2.0)


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        rospy.loginfo("test节点已关闭")