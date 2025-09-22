#!/usr/bin/env python3
import rospy
import serial
import json

commands = []
ser = None
def add_cmd(cmd_l,cmd_r):
    global commands
    # 构造JSON命令
    cmds = [int(cmd_l), int(-cmd_r)]
    for i in range(2):
        commands.append({
            "T": 10010,
            "id": i+1,
            "cmd": cmds[i],
            "act": 2
        })

def run():
    global commands
    # 发送串口命令
    if len(commands) != 0:
        ser.write(json.dumps(commands.pop(0)).encode() + b'\n')

def stop():
    rospy.init_node('stop', anonymous=True)
    
    add_cmd(0,0)
    run()
    rospy.sleep(0.01)
    run()

if __name__ == '__main__':
    # 初始化串口
    ser = serial.Serial("/dev/ttyACM0", baudrate=115200, dsrdtr=None)
    ser.setRTS(False)
    ser.setDTR(False)
    try:
        stop()
    except rospy.ROSInterruptException:
        rospy.loginfo("节点已关闭")