#!/usr/bin/env python3
"""
visual_mapper.py

简化版“模仿 rtabmap”节点：
- 订阅相机 topic（RGB, depth, points, camera_info）
- 基于特征做视觉里程计（VO）
- 聚合点云，发布全局 pointcloud (/map_points)
- 发布二维占据栅格 (/map)（OccupancyGrid）
- 发布里程计（/odom）和 TF（map->odom, odom->camera_frame）
- 提供保存地图的命令（可用 map_server 保存 /map，或用 pcl_ros 保存点云）
"""

import rospy
import tf
import tf2_ros
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from nav_msgs.msg import OccupancyGrid, MapMetaData, Odometry
from geometry_msgs.msg import Pose, PoseStamped, TransformStamped
from std_srvs.srv import Empty, EmptyResponse
from sensor_msgs import point_cloud2
from cv_bridge import CvBridge
import cv2
import numpy as np
import time
import subprocess
import threading

# try ros_numpy for speed; if not present fallback to point_cloud2
try:
    import ros_numpy
    HAVE_ROS_NUMPY = True
except Exception:
    HAVE_ROS_NUMPY = False

FRAME_MAP = "map"
FRAME_ODOM = "odom"
# camera frame will be taken from camera_info.header.frame_id when available

class VisualMapperNode:
    def __init__(self):
        rospy.init_node("visual_mapper", anonymous=False)

        # parameters
        self.voxel_resolution = rospy.get_param("~voxel_resolution", 0.1)   # meters for 2D and 3D downsample
        self.grid_size = rospy.get_param("~grid_size_m", 80.0)             # +/- in meters for occupancy grid
        self.grid_resolution = rospy.get_param("~grid_resolution", 0.1)    # occupancygrid resolution (m/cell)
        self.max_points = rospy.get_param("~max_map_points", 2_000_000)

        # topics (user provided)
        rgb_topic = rospy.get_param("~rgb_topic", "/ascamera_hp60c/rgb0/image")
        rgb_info_topic = rospy.get_param("~rgb_info_topic", "/ascamera_hp60c/rgb0/camera_info")
        depth_topic = rospy.get_param("~depth_topic", "/ascamera_hp60c/depth0/image_raw")
        depth_info_topic = rospy.get_param("~depth_info_topic", "/ascamera_hp60c/depth0/camera_info")
        points_topic = rospy.get_param("~points_topic", "/ascamera_hp60c/depth0/points")

        # publishers
        self.map_pc_pub = rospy.Publisher("map_points", PointCloud2, queue_size=1)
        self.occ_pub = rospy.Publisher("map", OccupancyGrid, queue_size=1)
        self.odom_pub = rospy.Publisher("odom", Odometry, queue_size=5)

        # TF broadcasters
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()
        self.tf_listener = tf.TransformListener()

        # subscribers
        self.bridge = CvBridge()
        rospy.Subscriber(rgb_topic, Image, self.cb_rgb, queue_size=3)
        rospy.Subscriber(depth_topic, Image, self.cb_depth, queue_size=3)
        rospy.Subscriber(points_topic, PointCloud2, self.cb_points, queue_size=2)
        rospy.Subscriber(rgb_info_topic, CameraInfo, self.cb_caminfo, queue_size=1)
        rospy.Subscriber(depth_info_topic, CameraInfo, self.cb_depthinfo, queue_size=1)

        # service to save map (calls map_saver)
        rospy.Service("~save_map", Empty, self.srv_save_map)

        # VO internal
        self.K = None           # intrinsic matrix
        self.depth_K = None
        self.camera_frame = None

        self.prev_gray = None
        self.prev_kp = None
        self.prev_desc = None
        self.prev_depth = None

        self.orb = cv2.ORB_create(3000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # accumulated pose (map <- camera)
        self.pose = np.eye(4, dtype=np.float64)

        # aggregated global pointcloud (list of Nx3)
        self.global_points = np.zeros((0,3), dtype=np.float32)
        self.global_lock = threading.Lock()

        # occupancy grid pre-allocate
        self.grid_width = int(self.grid_size / self.grid_resolution)
        self.grid_height = self.grid_width
        self.grid_origin_x = -self.grid_size/2.0
        self.grid_origin_y = -self.grid_size/2.0

        # a timer to publish grids / pointcloud periodically
        self.pub_timer = rospy.Timer(rospy.Duration(1.0), self.timer_publish)

        rospy.loginfo("Visual mapper started. Listening to: %s %s %s", rgb_topic, depth_topic, points_topic)

    # ---------- Callbacks ----------
    def cb_caminfo(self, msg:CameraInfo):
        if self.K is None:
            fx = msg.K[0]
            fy = msg.K[4]
            cx = msg.K[2]
            cy = msg.K[5]
            self.K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float64)
            rospy.loginfo("Got RGB camera info K: fx=%f fy=%f cx=%f cy=%f", fx, fy, cx, cy)
            self.camera_frame = msg.header.frame_id

    def cb_depthinfo(self, msg:CameraInfo):
        if self.depth_K is None:
            fx = msg.K[0]
            fy = msg.K[4]
            cx = msg.K[2]
            cy = msg.K[5]
            self.depth_K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float64)
            rospy.loginfo("Got depth camera info K.")

    def cb_depth(self, msg: Image):
        # store latest depth as float32 image in meters (assume msg encoding is 32FC1 or 16UC1)
        try:
            if msg.encoding == '32FC1' or msg.encoding == '32F':
                depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
            else:
                depth_raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
                # commonly depth comes as uint16 in mm
                if depth_raw.dtype == np.uint16:
                    depth = depth_raw.astype(np.float32) / 1000.0
                else:
                    depth = depth_raw.astype(np.float32)
            self.curr_depth = depth
        except Exception as e:
            rospy.logwarn("depth decode failed: %s", e)
            self.curr_depth = None

    def cb_rgb(self, msg: Image):
        # visual odometry pipeline
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if self.K is None:
            # cannot do VO yet
            self.prev_gray = gray
            return

        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_depth = getattr(self, "curr_depth", None)
            self.prev_kp, self.prev_desc = self.detect_and_desc(gray)
            return

        # detect and match
        kp, desc = self.detect_and_desc(gray)
        if desc is None or self.prev_desc is None:
            # update and return
            self.prev_gray = gray
            self.prev_depth = getattr(self, "curr_depth", None)
            self.prev_kp, self.prev_desc = kp, desc
            return

        matches = self.bf.match(self.prev_desc, desc)
        matches = sorted(matches, key=lambda x: x.distance)[:800]  # top matches

        # build matched 3D point lists using depth images (prev_depth and curr_depth)
        prev_pts3 = []
        curr_pts3 = []
        prev_depth = getattr(self, "prev_depth", None)
        curr_depth = getattr(self, "curr_depth", None)
        if prev_depth is None or curr_depth is None:
            # not enough depth info to compute metric transform -> fallback to scale-less essential
            # we skip pose update when no depth
            # update prev and return
            self.prev_gray = gray
            self.prev_depth = curr_depth
            self.prev_kp, self.prev_desc = kp, desc
            return

        fx = self.K[0,0]; fy = self.K[1,1]; cx = self.K[0,2]; cy = self.K[1,2]

        for m in matches:
            u1,v1 = self.prev_kp[m.queryIdx].pt
            u2,v2 = kp[m.trainIdx].pt
            # round indices
            x1,y1 = int(round(u1)), int(round(v1))
            x2,y2 = int(round(u2)), int(round(v2))
            if 0 <= x1 < prev_depth.shape[1] and 0 <= y1 < prev_depth.shape[0] and \
               0 <= x2 < curr_depth.shape[1] and 0 <= y2 < curr_depth.shape[0]:
                z1 = float(prev_depth[y1, x1])
                z2 = float(curr_depth[y2, x2])
                if z1 > 0.05 and z1 < 30.0 and z2 > 0.05 and z2 < 30.0:
                    X1 = ((u1 - cx) * z1) / fx
                    Y1 = ((v1 - cy) * z1) / fy
                    Z1 = z1
                    X2 = ((u2 - cx) * z2) / fx
                    Y2 = ((v2 - cy) * z2) / fy
                    Z2 = z2
                    prev_pts3.append([X1,Y1,Z1])
                    curr_pts3.append([X2,Y2,Z2])

        prev_pts3 = np.array(prev_pts3, dtype=np.float64)
        curr_pts3 = np.array(curr_pts3, dtype=np.float64)

        if prev_pts3.shape[0] < 6:
            # not enough 3D matches for metric transform
            self.prev_gray = gray
            self.prev_depth = curr_depth
            self.prev_kp, self.prev_desc = kp, desc
            return

        # compute rigid transform between prev_pts3 -> curr_pts3 using Umeyama (SVD)
        R, t, s = self.rigid_transform_3d(prev_pts3, curr_pts3)
        # build 4x4 transform T such that curr = T * prev_points (in homogeneous coordinates)
        T = np.eye(4, dtype=np.float64)
        T[:3,:3] = R
        T[:3,3] = t

        # accumulate pose: new_pose = old_pose * T
        self.pose = np.dot(self.pose, T)

        # publish odom and tf
        self.publish_odom_tf()

        # update prev
        self.prev_gray = gray
        self.prev_depth = curr_depth
        self.prev_kp, self.prev_desc = kp, desc

    def cb_points(self, msg: PointCloud2):
        # convert incoming pointcloud into numpy Nx3, transform by current pose and append to global map
        pts = self.pointcloud2_to_xyz_array(msg)
        if pts is None or pts.shape[0] == 0:
            return
        # transform points (map <- camera): apply current pose
        ones = np.ones((pts.shape[0],1), dtype=np.float32)
        hom = np.hstack([pts, ones])
        transformed = (self.pose @ hom.T).T[:,:3]
        with self.global_lock:
            self.global_points = np.vstack([self.global_points, transformed.astype(np.float32)])
            # downsample / limit size
            if self.global_points.shape[0] > self.max_points:
                # simple voxel grid downsample
                self.global_points = self.voxel_downsample(self.global_points, self.voxel_resolution)

    # ---------- Utilities ----------
    def detect_and_desc(self, gray_img):
        kp = self.orb.detect(gray_img, None)
        kp, des = self.orb.compute(gray_img, kp)
        return kp, des

    def rigid_transform_3d(self, A, B):
        """
        Compute rigid transform (R,t) and scale s such that B ≈ s * R * A + t
        Using Umeyama method (allows scale).
        Returns R(3x3), t(3,), s (scalar)
        """
        assert A.shape == B.shape
        n = A.shape[0]
        mu_A = A.mean(axis=0)
        mu_B = B.mean(axis=0)
        X = A - mu_A
        Y = B - mu_B
        S = (Y.T @ X) / n
        U, D, Vt = np.linalg.svd(S)
        R = U @ Vt
        # ensure rotation
        if np.linalg.det(R) < 0:
            Vt[-1,:] *= -1
            R = U @ Vt
        varA = np.sum(X**2) / n
        s = np.trace(np.diag(D)) / varA
        t = mu_B - s * R @ mu_A
        return R, t, s

    def pointcloud2_to_xyz_array(self, cloud_msg):
        # try ros_numpy
        try:
            if HAVE_ROS_NUMPY:
                pc = ros_numpy.point_cloud2.pointcloud2_to_xyz_array(cloud_msg, remove_nans=True)
                return pc.astype(np.float32)
            else:
                # fallback to sensor_msgs.point_cloud2.read_points
                points = []
                for p in point_cloud2.read_points(cloud_msg, field_names=("x","y","z"), skip_nans=True):
                    points.append([p[0], p[1], p[2]])
                if len(points) == 0:
                    return None
                return np.array(points, dtype=np.float32)
        except Exception as e:
            rospy.logwarn("pc convert failed: %s", e)
            return None

    def voxel_downsample(self, pts, leaf):
        if pts.shape[0] == 0:
            return pts
        keys = np.floor(pts / leaf).astype(np.int64)
        # unique rows
        _, idx = np.unique(keys, axis=0, return_index=True)
        return pts[idx,:]

    def publish_odom_tf(self):
        # publish odometry message and TF transforms
        # pose is 4x4 map <- camera
        with self.global_lock:
            T = self.pose.copy()
        # publish odom as pose relative to map (we do map->odom identity and odom->camera = T but simpler: publish odom equal to map->camera)
        # We'll publish: map -> odom (identity) and odom -> camera (T)
        # So map->camera = map->odom * odom->camera = T
        # publish TF map -> odom (identity)
        t1 = TransformStamped()
        t1.header.stamp = rospy.Time.now()
        t1.header.frame_id = FRAME_MAP
        t1.child_frame_id = FRAME_ODOM
        t1.transform.translation.x = 0.0
        t1.transform.translation.y = 0.0
        t1.transform.translation.z = 0.0
        t1.transform.rotation.x = 0.0
        t1.transform.rotation.y = 0.0
        t1.transform.rotation.z = 0.0
        t1.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t1)

        # publish TF odom -> camera_frame
        t2 = TransformStamped()
        t2.header.stamp = rospy.Time.now()
        t2.header.frame_id = FRAME_ODOM
        child_frame = self.camera_frame if self.camera_frame is not None else "camera"
        t2.child_frame_id = child_frame
        translation = T[:3,3]
        rot = tf.transformations.quaternion_from_matrix(T)
        t2.transform.translation.x = float(translation[0])
        t2.transform.translation.y = float(translation[1])
        t2.transform.translation.z = float(translation[2])
        t2.transform.rotation.x = float(rot[0])
        t2.transform.rotation.y = float(rot[1])
        t2.transform.rotation.z = float(rot[2])
        t2.transform.rotation.w = float(rot[3])
        self.tf_broadcaster.sendTransform(t2)

        # publish odom message (pose in map frame)
        od = Odometry()
        od.header.stamp = rospy.Time.now()
        od.header.frame_id = FRAME_MAP
        od.child_frame_id = child_frame
        od.pose.pose.position.x = float(translation[0])
        od.pose.pose.position.y = float(translation[1])
        od.pose.pose.position.z = float(translation[2])
        od.pose.pose.orientation.x = float(rot[0])
        od.pose.pose.orientation.y = float(rot[1])
        od.pose.pose.orientation.z = float(rot[2])
        od.pose.pose.orientation.w = float(rot[3])
        # no velocity information in this simple VO
        self.odom_pub.publish(od)

    def timer_publish(self, event):
        # publish aggregated pointcloud and occupancy grid
        with self.global_lock:
            if self.global_points.shape[0] == 0:
                return
            # downsample for publish
            pts = self.voxel_downsample(self.global_points, self.voxel_resolution)
            # create PointCloud2
            header = rospy.Header()
            header.stamp = rospy.Time.now()
            header.frame_id = FRAME_MAP
            cloud_msg = point_cloud2.create_cloud_xyz32(header, pts.tolist())
            self.map_pc_pub.publish(cloud_msg)

            # publish occupancy grid (2D projection)
            occ = self.points_to_occupancygrid(pts)
            occ.header = header
            self.occ_pub.publish(occ)

    def points_to_occupancygrid(self, pts):
        # project points to XY, build occupancy grid
        W = int(self.grid_size / self.grid_resolution)
        H = W
        grid = -1 * np.ones((H, W), dtype=np.int8)  # -1 unknown, 0 free, 100 occupied
        # simple approach: mark cells with any point as occupied
        xs = pts[:,0]
        ys = pts[:,1]
        ix = np.floor((xs - self.grid_origin_x) / self.grid_resolution).astype(np.int32)
        iy = np.floor((ys - self.grid_origin_y) / self.grid_resolution).astype(np.int32)
        valid = np.logical_and(np.logical_and(ix>=0, ix<W), np.logical_and(iy>=0, iy<H))
        ix = ix[valid]; iy = iy[valid]
        grid[iy, ix] = 100
        # convert to row-major L to R bottom-to-top expected by map_server:
        # nav_msgs/OccupancyGrid.data is row-major, starting at (0,0) cell = map origin (lower-left).
        data = grid.flatten(order='C').tolist()  # C order corresponds to row-major (y fastest)
        # but need to make sure coordinate orientation matches origin; here we set origin in MapMetaData
        occ = OccupancyGrid()
        occ.info = MapMetaData()
        occ.info.resolution = self.grid_resolution
        occ.info.width = W
        occ.info.height = H
        occ.info.origin.position.x = self.grid_origin_x
        occ.info.origin.position.y = self.grid_origin_y
        occ.info.origin.position.z = 0.0
        # orientation identity
        occ.info.origin.orientation.w = 1.0
        occ.data = data
        return occ

    def srv_save_map(self, req):
        # recommend user to use map_saver externally; here we call rosrun map_server map_saver -f <name>
        name = rospy.get_param("~map_save_name", "visual_map")
        rospy.loginfo("Saving /map to %s (via map_server map_saver)...", name)
        try:
            subprocess.check_call(["rosrun", "map_server", "map_saver", "-f", name])
            rospy.loginfo("map_saver finished")
        except Exception as e:
            rospy.logerr("map_saver failed: %s", e)
        return EmptyResponse()

if __name__ == "__main__":
    node = VisualMapperNode()
    rospy.spin()
