#!/usr/bin/env python3
"""
camera_publisher_node.py
A generic ROS1 node that reads frames from a USB/Video4Linux camera (or other sources through OpenCV)
and publishes sensor_msgs/Image messages.

Parameters (rosparam or private params):
  ~device: (string or int) "/dev/video0" or "0" (default "/dev/video0")
  ~topic: (string) image topic to publish (default "/camera/image_raw")
  ~frame_id: (string) header.frame_id (default "camera")
  ~width: (int) desired width (optional)
  ~height: (int) desired height (optional)
  ~fps: (int/float) desired camera fps (optional)
  ~encoding: (string) "bgr8" or "mono8" (default autodetect -> "bgr8")
  ~reconnect_delay: (float) seconds to wait before trying to reopen camera on failure (default 2.0)
  ~use_camera_info: (bool) publish CameraInfo? (default False) -- stub only
  ~camera_name: (string) camera name for CameraInfo (optional)

  rosrun movement_control camera_publisher_node.py _device:=/dev/video0 _topic:=/camera/image_raw _width:=1280 _height:=720 _fps:=30 _rotate:=180

新增参数（用于翻转/旋转）:
  ~flip_horizontal: (bool) 左右镜像翻转 (default False)
  ~flip_vertical: (bool) 上下镜像翻转 (default False)
  ~rotate: (int) 顺时针旋转角度。可选: 0, 90, 180, 270 (default 0)

其它参数同之前脚本。
"""

import rospy
import cv2
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Header
from cv_bridge import CvBridge, CvBridgeError
import time
import sys

class CameraPublisher:
    def __init__(self):
        # Params (private)
        p = rospy.get_param
        self.device = p('~device', '/dev/video10')
        self.topic = p('~topic', '/camera/image_raw')
        self.frame_id = p('~frame_id', 'camera')
        self.width = p('~width', None)
        self.height = p('~height', None)
        self.fps = p('~fps', None)
        self.encoding = p('~encoding', None)  # if None, will autodetect from frame shape
        self.reconnect_delay = float(p('~reconnect_delay', 2.0))
        self.use_camera_info = bool(p('~use_camera_info', False))
        self.camera_name = p('~camera_name', 'camera')

        # New flip/rotate params
        self.flip_horizontal = bool(p('~flip_horizontal', False))  # 左右镜像
        self.flip_vertical = bool(p('~flip_vertical', False))      # 上下镜像
        self.rotate = int(p('~rotate', 0))                         # 支持 0,90,180,270

        if self.rotate not in (0, 90, 180, 270):
            rospy.logwarn("Unsupported rotate value %s. Using 0.", self.rotate)
            self.rotate = 0

        # publisher
        self.pub = rospy.Publisher(self.topic, Image, queue_size=2)
        # optional camera info publisher stub
        if self.use_camera_info:
            self.ci_pub = rospy.Publisher(self.topic.replace('image', 'camera_info'), CameraInfo, queue_size=1)
        else:
            self.ci_pub = None

        self.bridge = CvBridge()
        self.cap = None

        # open camera
        self.open_camera()

    def open_camera(self):
        # Accept numeric string "0" or int 0, or device path "/dev/video0"
        device = self.device
        try:
            # allow integers passed as strings
            if isinstance(device, str) and device.isdigit():
                device_arg = int(device)
                self.cap = cv2.VideoCapture(device_arg)
            else:
                # If device looks like /dev/videoX use V4L2 explicit flag to be more reliable
                if isinstance(device, str) and device.startswith('/dev/'):
                    self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
                else:
                    # try generic
                    try:
                        device_arg = int(device)
                        self.cap = cv2.VideoCapture(device_arg)
                    except Exception:
                        self.cap = cv2.VideoCapture(device)
        except Exception as e:
            rospy.logerr("Failed to create VideoCapture: %s", e)
            self.cap = None

        if self.cap is None or not self.cap.isOpened():
            rospy.logwarn("Cannot open camera device '%s' (will retry).", self.device)
            self.cap = None
            return False

        rospy.loginfo("Opened camera device '%s'", self.device)

        # set resolution/fps if provided
        if self.width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
        if self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
        if self.fps:
            self.cap.set(cv2.CAP_PROP_FPS, float(self.fps))

        # Query actual properties
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = int(self.cap.get(cv2.CAP_PROP_FPS)) if self.cap.get(cv2.CAP_PROP_FPS)>0 else None
        rospy.loginfo("Camera opened: %dx%d %sFPS", w, h, f if f else "?")
        rospy.loginfo("flip_horizontal=%s, flip_vertical=%s, rotate=%d", self.flip_horizontal, self.flip_vertical, self.rotate)
        return True

    def apply_flip_and_rotate(self, frame):
        """
        对 frame 应用翻转与旋转，返回处理后的 frame。
        执行顺序：先翻转（水平/垂直），再旋转（rotate 参数）。
        flip_horizontal: True -> 左右镜像
        flip_vertical: True -> 上下镜像
        如果两者都为 True，会执行 cv2.flip(..., -1)（上下左右都翻转）。
        rotate: 0/90/180/270 顺时针角度
        """
        if frame is None:
            return frame

        # 翻转
        if self.flip_horizontal and self.flip_vertical:
            # both -> flipCode = -1
            frame = cv2.flip(frame, -1)
        elif self.flip_horizontal:
            frame = cv2.flip(frame, 1)  # horizontal
        elif self.flip_vertical:
            frame = cv2.flip(frame, 0)  # vertical

        # 旋转 (顺时针)
        if self.rotate == 90:
            # OpenCV rotate is counter-clockwise constants -> use transpose+flip or rotateClockwise90 workaround
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotate == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotate == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # else 0 -> nothing

        return frame

    def publish_loop(self):
        rate_hz = 30.0
        if self.fps:
            try:
                rate_hz = float(self.fps)
            except:
                pass
        rate = rospy.Rate(rate_hz)

        while not rospy.is_shutdown():
            if self.cap is None:
                ok = self.open_camera()
                if not ok:
                    rospy.logwarn_throttle(10, "Camera not open, retrying in %.1fs", self.reconnect_delay)
                    time.sleep(self.reconnect_delay)
                    continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                rospy.logwarn("Failed to read frame from camera. Reopening...")
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None
                time.sleep(self.reconnect_delay)
                continue

            # apply flip/rotate before publishing
            try:
                frame = self.apply_flip_and_rotate(frame)
            except Exception as e:
                rospy.logerr("Error applying flip/rotate: %s", e)

            # Determine encoding if not set
            if self.encoding is None:
                if len(frame.shape) == 2 or frame.shape[2] == 1:
                    enc = 'mono8'
                else:
                    enc = 'bgr8'  # OpenCV default is BGR
            else:
                enc = self.encoding

            # Create header
            header = Header()
            header.stamp = rospy.Time.now()
            header.frame_id = self.frame_id

            # Convert and publish
            try:
                img_msg = self.bridge.cv2_to_imgmsg(frame, encoding=enc)
                img_msg.header = header
                self.pub.publish(img_msg)
            except CvBridgeError as e:
                rospy.logerr("CvBridge error: %s", e)

            # Optionally publish a minimal CameraInfo (you probably want to fill this from a calibration YAML)
            if self.ci_pub:
                ci = CameraInfo()
                ci.header = header
                ci.width = frame.shape[1]
                ci.height = frame.shape[0]
                ci.header.frame_id = self.frame_id
                ci.header.stamp = header.stamp
                # NOTE: for real use, fill K, D, R, P from calibration file
                self.ci_pub.publish(ci)

            # Sleep -- use small sleep to be responsive, but we let actual fps be controlled by camera/read rate
            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break

        # cleanup
        if self.cap:
            self.cap.release()


def main():
    rospy.init_node('usb_camera_publisher', anonymous=False)
    cp = CameraPublisher()
    rospy.loginfo("usb_camera_publisher started, publishing to %s", cp.topic)
    try:
        cp.publish_loop()
    except rospy.ROSInterruptException:
        pass
    rospy.loginfo("usb_camera_publisher shutting down.")


if __name__ == '__main__':
    main()
