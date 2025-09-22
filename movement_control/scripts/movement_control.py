#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Imu
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Pose2D
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Float32MultiArray
import math
import numpy as np
import serial
import json
    
def KinematicModel(state,control,dt,d,a):
    """机器人运动学模型 yaw为小车x轴与世界x轴的角,向上为正
        Args:
            state (_type_): 状态量---x,y,yaw,v_x,v_y,w,v_l,v_r
            control (_type_): 控制量---v_l,v_r
            dt (_type_): 离散时间

        Returns:
            _type_: 下一步的状态
    """
    state[6] = control[0]
    state[7] = control[1]
    state[3] = (control[0] + control[1]) / 2    #v_x
    state[5] = (control[1] - control[0]) / (2*d)    #w
    state[4] = - state[5] * a   #v_y
    state[0] += state[3] * math.cos(state[2]) * dt - state[4] * math.sin(state[2]) * dt
    state[1] += state[3] * math.sin(state[2]) * dt + state[4] * math.cos(state[2]) * dt
    state[2] += state[5] * dt
    return state

def Vel_to_Cmd(v):
    return v * 60.0 / 0.316

def Cmd_to_Vel(cmd):
    return cmd / 60.0 * 0.316

def get_integers_in_range(start, end):
    min_int = math.ceil(start)
    max_int = math.floor(end)
    return list(range(min_int, max_int + 1))
    
class DWA:
    def __init__(self):
        # 离散时间间隔
        self.dt = 0.1
        # 轨迹推算时间长度
        self.predict_time = 3.0  #s

        self.a_max = 0.34 #m/s^2
        # 线速度边界
        self.v_max = 0.5793 #m/s
        self.v_min = -0.5793 #m/s

        # 采样分辨率 
        self.v_sample = 0.01  #m/s
        self.d = 0.215
        self.a = 0.15

        # 轨迹评价函数系数
        self.alpha = 1.0
        self.beta = 1.0
        self.gamma = 1.0
        self.robot_radius = 0.5  # [m] for collision check
        self.judge_distance = 10 # 若与障碍物的最小距离大于阈值（例如这里设置的阈值为robot_radius+0.2）,则设为一个较大的常值

    def dwa_control(self,state,goal,obstacle):
        """滚动窗口算法入口
        Returns:
            _type_: 控制量、轨迹（便于绘画）
        """
        control,trajectory = self.trajectory_evaluation(state,goal,obstacle)
        
        return control,trajectory


    def cal_dynamic_window_vel(self,state,obstacle,v_l,v_r):
        """
        计算速度取值范围
        """
        vl_min = max(self.v_min, v_l - self.a_max * self.dt)
        vl_max = min(self.v_max, v_l + self.a_max * self.dt, np.sqrt(2*self._dist(state,obstacle)*self.a_max))
        vr_min = max(self.v_min, v_r - self.a_max * self.dt)
        vr_max = min(self.v_max, v_r + self.a_max * self.dt, np.sqrt(2*self._dist(state,obstacle)*self.a_max))
        return [vl_min,vl_max,vr_min,vr_max]
    

    def trajectory_predict(self,state_init, v_l, v_r):
        state = np.array(state_init)
        trajectory = state
        time = 0
        # 在预测时间段内
        while time <= self.predict_time:
            state = KinematicModel(state, [v_l,v_r], self.dt, self.d, self.a) # 运动学模型
            trajectory = np.vstack((trajectory, state))
            time += self.dt

        return trajectory

    def trajectory_evaluation(self,state,goal,obstacle):
        """
        轨迹评价函数,评价越高，轨迹越优
        """
        G_max = -float('inf') # 最优评价
        trajectory_opt = state # 最优轨迹
        control_opt = [0.,0.] # 最优控制
        dynamic_window_vel = self.cal_dynamic_window_vel(state,obstacle,state[6], state[7]) # 第1步--计算速度空间

        # 在速度空间中按照预先设定的分辨率采样
        for cmd_l in get_integers_in_range(Vel_to_Cmd(dynamic_window_vel[0]),Vel_to_Cmd(dynamic_window_vel[1])):
            for cmd_r in get_integers_in_range(Vel_to_Cmd(dynamic_window_vel[2]),Vel_to_Cmd(dynamic_window_vel[3])):

                trajectory = self.trajectory_predict(state, Cmd_to_Vel(cmd_l), Cmd_to_Vel(cmd_r))  # 第2步--轨迹推算

                dist_eval = self.alpha*self.__dist(trajectory,obstacle)
                vel_eval = self.beta*self.__velocity(trajectory,goal)
                dis_eval = self.gamma*self.__distance(trajectory,goal)
                G = dist_eval+vel_eval+dis_eval # 第3步--轨迹评价

                if G_max<=G:
                    G_max = G
                    trajectory_opt = trajectory
                    control_opt = [cmd_l,cmd_r]

        return np.array(control_opt), trajectory_opt

    def _dist(self,state,obstacle):
        """
        计算当前移动机器人距离障碍物最近的几何距离

        Returns:
            _type_: 移动机器人距离障碍物最近的几何距离
        """
        ox = obstacle[:, 0]
        oy = obstacle[:, 1]
        dx = state[0,None] - ox[:, None]
        dy = state[1,None] - oy[:, None]
        r = np.hypot(dx, dy)
        return np.min(r)

    def __dist(self,trajectory,obstacle):
        """
        距离障碍物评价函数
        表示当前速度下对应模拟轨迹与障碍物之间的最近距离；
        如果没有障碍物或者最近距离大于设定的阈值，那么就将其值设为一个较大的常数值。
        """
        if len(obstacle)==0:
            return self.judge_distance
        ox = obstacle[:, 0]
        oy = obstacle[:, 1]
        dx = trajectory[:, 0] - ox[:, None]
        dy = trajectory[:, 1] - oy[:, None]
        r = np.hypot(dx, dy)
        return np.min(r) if np.array(r <self.robot_radius+0.6).any() else self.judge_distance

    def __velocity(self,trajectory, goal):
        """
        速度评价函数， 表示当前的速度大小
        """
        vel = np.sqrt(trajectory[-1,3]**2+trajectory[-1,4]**2)
        return self.sigmoid(vel)
    
    def __distance(self,trajectory, goal):
        """
        距离目标评价函数
        """
        dx = goal[0] - trajectory[-1, 0]
        dy = goal[1] - trajectory[-1, 1]
        dxs = goal[0] - trajectory[0, 0]
        dys = goal[1] - trajectory[0, 1]
        return self.sigmoid(np.sqrt(dxs**2+dys**2)-np.sqrt(dx**2+dy**2))
    
    def sigmoid(self,x):
        return 1/(1+math.e**(-x))

car = DWA()
car_state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
commands = []
received_pose = [0,0,0]
ob = np.array([[99,99]])
laser_data = []
ser = None
stop = False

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

'''def Pose2DCallback(msg):
    global received_pose
    received_pose[0] = -msg.x
    received_pose[1] = -msg.y
    received_pose[2] = msg.theta'''

def LaserScancallback(msg):
    global laser_data
    laser_data = msg.ranges

#calculate the obstacles
def cal_ob():
    global ob, laser_data, car_state,stop
    ob = np.array([[99,99]])
    stop = False
    #860
    for obstacle in range(215):
        length = laser_data[ 4 * obstacle ]
        if length < 12:
            if length < 0.6:
                stop = True
                break
            angle = car_state[2] + obstacle * 2 * math.pi / 215 - math.pi
            ob = np.vstack((ob,[car_state[0] + length * math.cos(angle),car_state[1] + length * math.sin(angle)]))
    if len(ob) == 0:
        ob = np.array([[99,99]])

def selfPositioncallback(msg):
    global received_pose
    received_pose[0]= msg.data[0]
    received_pose[1]= msg.data[1]
    received_pose[2]= msg.data[2]


def newPositioncallback(msg):
    global car,car_state,received_theta,received_pose,ob,stop
    goal = np.array([msg.data[0],msg.data[1]])
    if math.dist([car_state[0],car_state[1]],[msg.data[0],msg.data[1]]) > 0.1:
        if received_pose[0] != 0:
            car_state[0] = received_pose[0]
            car_state[1] = received_pose[1]
            car_state[2] = received_pose[2]

        cal_ob()
        if stop != True:
            cmd, _ = car.dwa_control(car_state, goal, ob)
            add_cmd(cmd[0],cmd[1])
            run()
            rospy.sleep(0.01)
            run()
            car_state = KinematicModel(car_state, Cmd_to_Vel(cmd), car.dt, car.d, car.a)  # simulate robot
            rospy.loginfo("(%.2f,%.2f) (%.2f,%.2f)",car_state[0],car_state[1],msg.data[0],msg.data[1])
            rospy.sleep(0.09)
        else:
            add_cmd(0,0)
            run()
            rospy.sleep(0.01)
            run()
    else:
        add_cmd(0,0)
        run()
        rospy.sleep(0.01)
        run()
        rospy.loginfo("Goal!!")



def movement_control():
    global received_pose
    """
    接收者节点主函数
    """
    # 初始化节点，命名为'movement_control'
    rospy.init_node('movement_control', anonymous=True)
    
    # 创建订阅者，订阅'chatter'话题
    # 当有新消息时调用callback函数
    rospy.Subscriber('self_position', Float32MultiArray, selfPositioncallback, queue_size = 1)
    #rospy.Subscriber('pose2D', Pose2D, Pose2DCallback, queue_size = 1)
    rospy.Subscriber('target_position', Float32MultiArray, newPositioncallback)
    rospy.Subscriber('scan', LaserScan, LaserScancallback, queue_size = 1)
    rospy.loginfo("Movement_control start...")
    rospy.spin()


if __name__ == '__main__':
    # 初始化串口
    ser = serial.Serial("/dev/ttyACM1", baudrate=115200, dsrdtr=None)
    ser.setRTS(False)
    ser.setDTR(False)
    try:
        movement_control()
    except rospy.ROSInterruptException:
        rospy.loginfo("监听器节点已关闭")