import os
import sys
import pickle
import numpy as np
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from ament_index_python.packages import get_package_share_directory

from geometry_msgs.msg import PoseWithCovarianceStamped
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker, MarkerArray

# Import track classes
package_share_dir = get_package_share_directory('dcsl_f1tenth')
vip_path = os.path.join(package_share_dir, 'VipPathOptimization')
sys.path.insert(0, vip_path)

from Track import Track
from CurvilinearTrack import CurvilinearTrack
from MapTrack import MapTrack

# --- Control Constants ---
GAIN = 3
STEER_MAX = 0.41     
KP_SPEED = 0.1
KFF = 0.9
K_S = 2         
LOW_PASS = 0.2
DAMPING = 0.05
class TrackFollower(Node):
    def __init__(self):
        super().__init__('track_follower')
        
        # Internal State
        self.current_pose = None
        self.velo = 0.0
        self.last_steer = 0.0
        self.previous_steer = 0.0
        self.heading_error = 0.0
        self.cross_track_error = 0.0
        self.planned_velo = 0.0
        self.lookahead = 2
        self.last_velo = 0.0
        self.angular_velo = 0.0
        
        # Load Track
        track_file = os.path.join(package_share_dir, 'VipPathOptimization', 'track.p')
        try:
            sys.modules['__main__'].MapTrack = MapTrack
            with open(track_file, 'rb') as f:
                self.track = pickle.load(f)
            self.get_logger().info('Successfully loaded track data')
        except Exception as e:
            self.get_logger().error(f'Failed to load track: {e}')
            self.track = None

        # QoS for Sim (Reliable is usually better for core navigation topics)
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5
        )

        # Subs and Pubs
        self.amcl_subscription = self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self.amcl_pose_callback, qos_profile)
        
        self.odom_subscription = self.create_subscription(
            Odometry, '/ego_racecar/odom', self.odom_callback, qos_profile)
        
        self.drive_publisher = self.create_publisher(
            AckermannDriveStamped, '/drive', 1)
        
        self.marker_publisher = self.create_publisher(
            MarkerArray, '/visualization_marker_array', 1)
       

        # 50Hz Control Loop
        self.timer = self.create_timer(1/50, self.control_loop_callback)
        self.get_logger().info('TrackFollower initialized with Look-Ahead Stanley')

    def amcl_pose_callback(self, msg: PoseWithCovarianceStamped):
        self.current_pose = msg.pose.pose
        x = self.current_pose.position.x
        y = self.current_pose.position.y
        
        # Get orientation
        qz = self.current_pose.orientation.z
        qw = self.current_pose.orientation.w
        yaw = 2 * np.arctan2(qz, qw)

        x_front = x
        y_front = y
        
        # 1. Find the point we are actually looking at (Look-Ahead)
        look_idx = self.get_look_ahead_index(x_front, y_front)
        
        
        if look_idx is not None:
            info = self.get_track_info_at_point(look_idx)
            
            # 2. Update errors based on the Look-Ahead point
            # Heading error is current yaw vs target heading
            self.heading_error = self.normalize_angle(info['heading'] - yaw)
            
            # Cross track error (Distance from nearest point, used in Stanley)
            nearest_index, nearest_dist = self.find_nearest_track_point(x, y)

            path_point = self.track.r[nearest_index]
            next_idx = (nearest_index + 1) % self.track.discretized_raceline_len

            path_vec = self.track.r[next_idx] - path_point
            theta = np.arctan2(path_vec[1], path_vec[0]) - 3.14 / 2

            diff_vec = (x,y) - path_point

            x_new = diff_vec[0]*np.cos(theta)+diff_vec[1]*np.sin(theta)

            # Cross product gives relative left/right
            self.cross_track_error = x_new
            
            self.planned_velo = info['speed'] if info['speed'] is not None else 1.0

    def odom_callback(self, msg: Odometry):
        self.velo = msg.twist.twist.linear.x
        self.last_velo = self.velo
        self.angular_velo = msg.twist.twist.angular.z

    def control_loop_callback(self):
        if self.current_pose is None or self.track is None:
            return

        # Stanley Control Law
        # steer = heading_error + atan( (k * cross_track_error) / (velocity + k_soft) )
        raw_steer = self.heading_error + self.normalize_angle(np.arctan2(GAIN * self.cross_track_error, self.velo + K_S)) - DAMPING * self.angular_velo
        
        # Apply Low-Pass Filter for smoothness
        steer = ((1-LOW_PASS) * raw_steer) + (LOW_PASS * self.last_steer)
        steer = np.clip(steer, -STEER_MAX, STEER_MAX)
        self.last_steer = steer

        # Speed P-Controller with Feed-forward
        velo_error = self.planned_velo - self.velo
        speed = (KFF * self.planned_velo) + (KP_SPEED * velo_error)

        # Publish Command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'ego_racecar/base_link'
        drive_msg.drive.speed = float(speed)
        drive_msg.drive.steering_angle = float(steer)
        self.drive_publisher.publish(drive_msg)

    def get_look_ahead_index(self, x, y):
        nearest_idx, _ = self.find_nearest_track_point(x, y)
        if nearest_idx is None: return None
        
        # Estimate index skip based on 0.1m discretization
        return (nearest_idx + self.lookahead) % self.track.discretized_raceline_len

    def find_nearest_track_point(self, x, y):
        if self.track is None or not hasattr(self.track, 'r'):
            return None, 0.0
        
        distances = np.linalg.norm(self.track.r - np.array([x, y]), axis=1)
        idx = np.argmin(distances)
        if x < self.track.r[idx][0]:
            distances[idx] = distances[idx] * -1

        return idx, distances[idx]

    def get_track_info_at_point(self, index):
        # Safety check for the IndexError you encountered earlier
        max_idx = self.track.discretized_raceline_len
        idx = index % max_idx
        
        def get_attr(name):
            if hasattr(self.track, name):
                arr = getattr(self.track, name)
                return arr[idx] if len(arr) > idx else None
            return None

        # Speed lookup logic
        speed = 1.0
        if hasattr(self.track, 'raceline_speed_s'):
            s = (idx / (max_idx - 1)) * self.track.raceline_len_m
            speed = float(self.track.raceline_speed_s(s))

        return {
            'heading': get_attr('raceline_headings'),
            'speed': speed
        }

    def normalize_angle(self, angle):
        while angle > np.pi: angle -= 2.0 * np.pi
        while angle < -np.pi: angle += 2.0 * np.pi
        return angle

def main(args=None):
    rclpy.init(args=args)
    node = TrackFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()