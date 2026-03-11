import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped

class LocalMaplessPlanner(Node):
    def __init__(self):
        super().__init__('local_mapless_planner')

        # Vehicle and Tracking Parameters
        self.wheelbase = 0.33             # L: Vehicle wheelbase (meters)
        self.lookahead_distance = 1   # L_d: Pure Pursuit lookahead (meters)
        self.steer_max = 0.41             # Maximum steering angle (radians)
        
        # Velocity Parameters
        self.v_max = 11
        self.v_min = 3
        self.k_v = (self.v_max/self.v_min - 1) / self.steer_max                 # Braking constant for sharp turns
        
        # State
        self.current_velocity = 0.0

        # Subscriptions
        self.odom_sub = self.create_subscription(
            Odometry, '/ego_racecar/odom', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)

        # Publisher
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)

    def odom_callback(self, msg):
        self.current_velocity = msg.twist.twist.linear.x

    def scan_callback(self, msg):
        ranges = np.array(msg.ranges)
        
        # Filter invalid ranges
        ranges = np.nan_to_num(ranges, posinf=10.0, neginf=0.0)
        ranges = np.clip(ranges, 0.0, 10.0)

        HALFPI = np.pi / 2.5
        angle_inc = msg.angle_increment

        # 1. Isolate the front-left and front-right quadrants (0 to pi/2, and 0 to -pi/2)
        # Calculate indices for 0 (center), +pi/2 (left), and -pi/2 (right)
        center_idx = int((0.0 - msg.angle_min) / angle_inc)
        left_idx = int((HALFPI - msg.angle_min) / angle_inc)
        right_idx = int((-HALFPI - msg.angle_min) / angle_inc)

        # Extract symmetric arrays for left and right walls
        # Reversing the right array aligns its indices with the left array (spreading outward from center)
        left_ranges = ranges[center_idx:left_idx]
        right_ranges = ranges[right_idx:center_idx][::-1]

        # Ensure arrays are the exact same length for element-wise operations
        min_len = min(len(left_ranges), len(right_ranges))
        left_ranges = left_ranges[:min_len]
        right_ranges = right_ranges[:min_len]

        # Generate corresponding angles (0 to pi/2)
        angles = np.arange(min_len) * angle_inc

        # 2. Polar to Cartesian Conversion
        # Left wall coordinates
        x_L = left_ranges * np.cos(angles)
        y_L = left_ranges * np.sin(angles)
        
        # Right wall coordinates (angles are technically negative, so sin(-theta) = -sin(theta))
        x_R = right_ranges * np.cos(angles)
        y_R = -right_ranges * np.sin(angles)

        # 3. Centerline Waypoint Calculation (Midpoints)
        x_mid = (x_L + x_R) / 2.0
        y_mid = (y_L + y_R) / 2.0

        # Array of distances to each generated midpoint from the vehicle origin
        midpoint_distances = np.sqrt(x_mid**2 + y_mid**2)

        # 4. Target Selection for Pure Pursuit
        # Find the waypoint closest to the designated lookahead distance L_d
        distance_errors = np.abs(midpoint_distances - self.lookahead_distance)
        target_idx = np.argmin(distance_errors)

        x_t = x_mid[target_idx]
        y_t = y_mid[target_idx]
        L_d_actual = midpoint_distances[target_idx]

        # 5. Pure Pursuit Kinematics
        # Prevent division by zero if target is exactly at origin
        L_d_actual = max(L_d_actual, 1e-5) 
        
        # Steering derivation: delta = arctan(2 * L * y_t / L_d^2)
        steering_angle = np.arctan((2.0 * self.wheelbase * y_t) / (L_d_actual**2))
        steering_angle = np.clip(steering_angle, -self.steer_max, self.steer_max)

        # 6. Velocity Control
        velocity = max(self.v_min, self.v_max / (1.0 + self.k_v * abs(steering_angle)))

        # Publish Command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(steering_angle)
        drive_msg.drive.speed = float(velocity)
        
        self.drive_pub.publish(drive_msg)

def main(args=None):
    rclpy.init(args=args)
    node = LocalMaplessPlanner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()