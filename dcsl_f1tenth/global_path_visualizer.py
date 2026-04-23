"""
Node to publish the global raceline from track.p to RViz using nav_msgs/Path.
"""

import os
import sys
import pickle
import numpy as np
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
from ament_index_python.packages import get_package_share_directory

from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped

# Import track classes for pickle deserialization
package_share_dir = get_package_share_directory('dcsl_f1tenth')
vip_path = os.path.join(package_share_dir, 'VipPathOptimization')
sys.path.insert(0, vip_path)

try:
    from MapTrack import MapTrack
except ImportError:
    pass


class GlobalPathVisualizer(Node):
    def __init__(self):
        super().__init__('global_path_visualizer')

        self.declare_parameter('frame_id', 'sim_map') # or 'map' based on your TF tree
        self.frame_id = self.get_parameter('frame_id').value

        # Use Transient Local QoS so RViz sees the path even if it connects late
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1
        )

        self.path_publisher = self.create_publisher(
            Path,
            '/global_raceline',
            qos_profile
        )

        # Load the track
        self.track = self.load_track_data()

        if self.track is not None:
            self.publish_path()

    def load_track_data(self):
        track_file = os.path.join(vip_path, 'track.p')
        try:
            sys.modules['__main__'].MapTrack = MapTrack
            with open(track_file, 'rb') as f:
                track = pickle.load(f)
            self.get_logger().info(f'Loaded track with {track.discretized_raceline_len} points.')
            return track
        except Exception as e:
            self.get_logger().error(f'Failed to load track file: {e}')
            return None

    def publish_path(self):
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = self.frame_id

        # Iterate through the numpy array of points
        for i in range(self.track.discretized_raceline_len):
            pose_stamped = PoseStamped()
            pose_stamped.header.stamp = path_msg.header.stamp
            pose_stamped.header.frame_id = self.frame_id

            # Set Position
            pose_stamped.pose.position.x = float(self.track.r[i][0])
            pose_stamped.pose.position.y = float(self.track.r[i][1])
            pose_stamped.pose.position.z = 0.0

            # Set Orientation (Using the pre-calculated headings)
            # If raceline_headings is missing, we default to 0 (which is fine for RViz line rendering)
            heading = 0.0
            if hasattr(self.track, 'raceline_headings'):
                heading = float(self.track.raceline_headings[i])
            
            pose_stamped.pose.orientation.z = math.sin(heading / 2.0)
            pose_stamped.pose.orientation.w = math.cos(heading / 2.0)

            path_msg.poses.append(pose_stamped)

        # To make it a closed loop visually in RViz, optionally append the first point to the end
        if len(path_msg.poses) > 0:
            path_msg.poses.append(path_msg.poses[0])

        self.path_publisher.publish(path_msg)
        self.get_logger().info('Global raceline published to /global_raceline')


def main(args=None):
    rclpy.init(args=args)
    visualizer = GlobalPathVisualizer()
    
    # We only need to spin until the node is shut down. 
    # Because of Transient Local QoS, the single published message stays alive.
    try:
        rclpy.spin(visualizer)
    except KeyboardInterrupt:
        pass
    finally:
        visualizer.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()