#!/usr/bin/env python3
# ddsm_serial_proxy.py
# 串口代理：唯一打开串口 -> 发布 left/right rpm 到 ROS topic
# 同时保留 Flask HTTP 控制接口，把控制 JSON 写回串口
#
# 用法: rosrun your_pkg ddsm_serial_proxy.py _port:=/dev/ttyACM0 _baud:=115200 ...
#

import rospy
from std_msgs.msg import Float32, String
import serial, threading, time, json, os, math
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
my_speed = 0
my_speed1 = 0
target_speed = 0
target_speed1 = 0
accel = 0
commands = []
stop_start = 0

# global holders (thread safe by lock)
_serial = None
serial_lock = threading.Lock()
running = True

# publishers will be created after rospy.init_node
pub_left = None
pub_right = None
pub_raw = None

@app.route('/control', methods=['POST'])
def handle_control():
    global target_speed,target_speed1,accel  # 添加全局声明
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400
        # 参数验证
        convert_to_wheel_speeds(data)
        accel = data.get('accel')
        return jsonify({"status": "success", "commands": commands})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    
def add_cmd():
    # 构造JSON命令
    cmds = [my_speed, -my_speed1]
    for i in range(2):
        commands.append({
            "T": 10010,
            "id": i+1,
            "cmd": cmds[i],
            "act": accel
        })

def run():
    global pub_left, pub_right, pub_raw, _serial
    # 发送串口命令
    with serial_lock:
        if len(commands) != 0:
            com = commands.pop(0)
            _serial.write(json.dumps(com).encode() + b'\n')
            if pub_raw:
                pub_raw.publish(com)
            if com.get("id") == 1:
                pub_left.publish(com.get("cmd"))
            elif com.get("id") == 2:
                pub_right.publish(-com.get("cmd"))
            

def convert_to_wheel_speeds(data):
    global target_speed,target_speed1
    # 提取输入数据
    direction = -float(data.get('direction'))  # 方向范围: [-π, π]
    if direction == 0:
        direction += 0.01
    speed = float(data.get('speed',0))         # 速度范围: [0, 100]

    if speed == 0:
        target_speed = 0
        target_speed1 = 0
    else:
        if math.tan(direction)>0:
            if direction > 0:
                target_speed = speed
                target_speed1 = direction / math.pi * 2 * speed
            else:
                target_speed = -speed
                target_speed1 = -speed * 2 - direction / math.pi * 2 * speed
        else:
            if direction > 0:
                target_speed1 = speed
                target_speed = speed * 2 - direction / math.pi * 2 * speed
            else:
                target_speed1 = -speed
                target_speed = direction / math.pi * 2 * speed
        
        # 限幅处理（确保在-100到100范围内）
        target_speed = max(-250, min(250, target_speed))
        target_speed1 = max(-250, min(250, target_speed1))

def main():
    global pub_left, pub_right, pub_raw,_serial, running, my_speed, target_speed, my_speed1, target_speed1, stop_start, commands

    rospy.init_node("ddsm_serial_proxy", anonymous=False)

    http_host = rospy.get_param("~http_host", "0.0.0.0")
    http_port = int(rospy.get_param("~http_port", 5000))
    pub_left = rospy.Publisher("/ddsm/left_rpm", Float32, queue_size=5)
    pub_right = rospy.Publisher("/ddsm/right_rpm", Float32, queue_size=5)
    pub_raw = rospy.Publisher("/ddsm/raw_line", String, queue_size=10)

    # 初始化串口
    _serial = serial.Serial("/dev/ttyACM1", baudrate=115200, dsrdtr=None)
    _serial.setRTS(False)
    _serial.setDTR(False)


    # start flask in background thread (use Werkzeug dev server). Host/port from params
    flask_thread = threading.Thread(target=lambda: app.run(host=http_host, port=http_port, threaded=True, use_reloader=False), daemon=True)
    flask_thread.start()
    # ROS spin
    try:
        while not rospy.is_shutdown():
            if stop_start > 0:
                stop_start-= 0.05
            if target_speed == 0 and my_speed != 0 and my_speed != 1:
                stop_start = 3
                my_speed = 1
                my_speed1 = 1
                add_cmd()
            if stop_start <= 0 and my_speed == 1:
                my_speed = 0
                my_speed1 = 0
                add_cmd()
            if my_speed != target_speed and target_speed != 0:
                my_speed = target_speed
                stop_start = 0
                add_cmd()
            if my_speed1 != target_speed1 and target_speed1 != 0:
                my_speed1 = target_speed1
                stop_start = 0
                add_cmd()
            run()
            time.sleep(0.05)  # 控制变化速度
    except KeyboardInterrupt:
        pass

    running = False
    # close serial
    try:
        with serial_lock:
            if _serial and _serial.is_open:
                _serial.close()
    except:
        pass

if __name__ == "__main__":
    main()
