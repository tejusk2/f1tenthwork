"""
Node to publish initial pose estimate to AMCL for localization initialization.
"""

import os
import sys
import pickle
import math
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory

from geometry_msgs.msg import PoseWithCovarianceStamped

# Import track classes for loading track data
package_share_dir = get_package_share_directory('dcsl_f1tenth')
vip_path = os.path.join(package_share_dir, 'VipPathOptimization')
sys.path.insert(0, vip_path)

try:
    from Track import Track
    from CurvilinearTrack import CurvilinearTrack
    from MapTrack import MapTrack
    TRACK_CLASSES_AVAILABLE = True
except ImportError:
    TRACK_CLASSES_AVAILABLE = False


class InitialPosePublisher(Node):
    """Publishes initial pose to /initialpose topic for AMCL initialization."""

    def __init__(self):
        super().__init__('initial_pose_publisher')
        
        # Declare and get parameters
        self.declare_parameter('x', 0.0)
        self.declare_parameter('y', 0.0)
        self.declare_parameter('z', 0.0)
        self.declare_parameter('qx', 0.0)
        self.declare_parameter('qy', 0.0)
        self.declare_parameter('qz', 0.0)
        self.declare_parameter('qw', 1.0)
        self.declare_parameter('frame_id', 'sim_map')
        self.declare_parameter('use_track_start', True)
        
        x = self.get_parameter('x').value
        y = self.get_parameter('y').value
        z = self.get_parameter('z').value
        qx = self.get_parameter('qx').value
        qy = self.get_parameter('qy').value
        qz = self.get_parameter('qz').value
        qw = self.get_parameter('qw').value
        frame_id = self.get_parameter('frame_id').value
        use_track_start = self.get_parameter('use_track_start').value
        
        # Try to load track data for initial pose
        if use_track_start and TRACK_CLASSES_AVAILABLE:
            try:
                track_file = os.path.join(vip_path, 'track.p')
                with open(track_file, 'rb') as f:
                    sys.modules['__main__'].MapTrack = MapTrack
                    track = pickle.load(f)
                
                # Use first track point as initial position
                start_pos = track.r[0]  # [x, y]
                x, y = float(start_pos[0]), float(start_pos[1])
                
                # Get heading from first two track points
                if len(track.r) > 1:
                    dx = track.r[1][0] - track.r[0][0]
                    dy = track.r[1][1] - track.r[0][1]
                    heading = math.atan2(dy, dx)
                    qw = math.cos(heading / 2)
                    qz = math.sin(heading / 2)
                    qx = qy = 0.0
                
                self.get_logger().info(f'Using track start position: ({x:.2f}, {y:.2f}) with heading: {heading:.2f} rad')
                
            except Exception as e:
                self.get_logger().warn(f'Failed to load track for initial pose, using parameter values: {e}')
        
        # Create publisher
        self.publisher = self.create_publisher(
            PoseWithCovarianceStamped,
            '/initialpose',
            10
        )
        
        # Create a timer to publish the initial pose once after a delay
        self.timer = self.create_timer(1.0, self.publish_initial_pose)  # Increased delay
        self.published = False
        
        self.x = x
        self.y = y
        self.z = z
        self.qx = qx
        self.qy = qy
        self.qz = qz
        self.qw = qw
        self.frame_id = frame_id
        self.timer = self.create_timer(2.0, self.publish_initial_pose) 
        self.subscription = self.create_subscription(
            PoseWithCovarianceStamped,
            '/amcl_pose',
            self.amcl_pose_callback,
            10
        )
    def amcl_pose_callback(self, msg):
        # If we receive an amcl_pose, localization has started!
        if not self.published:
            self.get_logger().info('AMCL is now active and localizing.')
        self.published = True 
        self.timer.cancel() # Stop publishing initial pose
    def publish_initial_pose(self):
        """Publish the initial pose once and then destroy the timer."""
        if self.published:
            return
        
        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = self.frame_id
        
        pose_msg.pose.pose.position.x = self.x
        pose_msg.pose.pose.position.y = self.y
        pose_msg.pose.pose.position.z = self.z
        
        pose_msg.pose.pose.orientation.x = self.qx
        pose_msg.pose.pose.orientation.y = self.qy
        pose_msg.pose.pose.orientation.z = self.qz
        pose_msg.pose.pose.orientation.w = self.qw
        
        # Set covariance (small values indicate high confidence)
        pose_msg.pose.covariance = [
            0.01, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.01, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.01, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.01, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.01, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.01
        ]
        
        self.publisher.publish(pose_msg)
        self.get_logger().info(
            f'Published initial pose: x={self.x}, y={self.y}, z={self.z}, '
            f'qx={self.qx}, qy={self.qy}, qz={self.qz}, qw={self.qw}'
        )
        
        


def main(args=None):
    rclpy.init(args=args)
    publisher = InitialPosePublisher()
    rclpy.spin(publisher)


if __name__ == '__main__':
    main()
