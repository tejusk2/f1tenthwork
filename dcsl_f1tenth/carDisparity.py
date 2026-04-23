import rclpy
import time
import numpy as np
import math
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker


#Def consts
distance_threshold = 0.3
vmax = 4.3 #2
vmin = 0.7 #0.7
steer_max = 0.41
scaling_const = np.sqrt((vmax/vmin)-1) / steer_max


max_width = 0.7
min_width = 0.5

kW = (max_width-min_width) / (vmax) 

lookahead_limit = 15

stop = False
class CarDisparity(Node):
    def __init__(self):
        super().__init__('turn_left')
        #subscription section
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.listener_callback,
            10)
        self._last_log_time = 0.0

        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom', # Change to '/odom' if using the real car
            self.odom_callback,
            10
        )
        self.current_velocity = 1
        #publisher section
        self.publisher_ = self.create_publisher(AckermannDriveStamped, '/drive', 10)

        self.marker_pub = self.create_publisher(Marker, '/heading_marker', 10)

        self.mod_scan_pub = self.create_publisher(LaserScan, '/modified_scan', 10)

    
    def listener_callback(self, msg):
        now = time.time()
        ranges = np.array(msg.ranges)
        #DRS
        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))
        
        front = ranges[(np.argmin(np.abs(angles)))] #foward index
        if front < 0.3:
            stop = True
        else:
            stop = False    
        
        car_width = min(max_width, min_width + (kW * self.current_velocity))

        ranges = np.nan_to_num(ranges, posinf=10.0, neginf=0.0)
        ranges = np.clip(ranges, 0.0, 5.0) # 5.0 meters max lookahead


        STEERARC = np.pi / 2.5
        angle_increment = abs(msg.angle_max - msg.angle_min) / len(ranges)

        start_idx = int((-STEERARC - msg.angle_min) / angle_increment)
        end_idx = int((STEERARC - msg.angle_min) / angle_increment)

        start_idx = max(0, start_idx)
        end_idx = min(len(ranges), end_idx)

        ranges = ranges[start_idx:end_idx]

        if len(ranges) == 0:
            return

        mutable_ranges = np.copy(ranges)
        num_points = len(ranges)

        # np.diff = x[i+1] - x[i]
        differences = np.abs(np.diff(ranges))

        disparity_indices = np.where(differences > distance_threshold)[0]

        for idx in disparity_indices:
            if ranges[idx] < ranges[idx + 1]:
                min_dist = ranges[idx]
                direction = 1
                extend_from = idx + 1
            else:
                min_dist = ranges[idx + 1]
                direction = 0
                extend_from = idx

            safe_ratio = min(car_width / max(min_dist, 1e-5), 1.0)
            theta = np.arcsin(safe_ratio)
            num_indices = int(np.ceil(theta / angle_increment))
            
            # extend in forward direction (toward higher indices / left)
            if direction == 1:
                end_overwrite = min(extend_from + num_indices, num_points)
                mutable_ranges[extend_from:end_overwrite] = np.minimum(mutable_ranges[extend_from:end_overwrite], min_dist)
                
            # extend in backward direction (toward lower indices / right)
            elif direction == 0:
                start_overwrite = max(extend_from - num_indices + 1, 0)
                mutable_ranges[start_overwrite:extend_from+1] = np.minimum(mutable_ranges[start_overwrite:extend_from+1], min_dist)


        mutable_ranges = np.clip(mutable_ranges, 0.0, lookahead_limit)

        max_distance = np.max(mutable_ranges)

        max_indices = np.where(mutable_ranges == max_distance)[0]

        target_index = int(np.mean(max_indices))
        
        actual_max_distance = ranges[target_index]

        

        # Calculate target angle starting from the baseline of the cropped array (-pi/2)
        raw_target_angle = -STEERARC + (target_index * angle_increment)
        target_angle = np.clip(raw_target_angle, -steer_max, steer_max)

        velo = max(vmin, vmax / ((1 + (scaling_const * abs(target_angle)))**2)) 

        # driving logic
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link' 

        drive_msg.drive.steering_angle = float(target_angle)
        if stop:
            drive_msg.drive.speed = float(0.0)
        else:
            drive_msg.drive.speed = float(velo)    

        # Publish the message.
        self.publisher_.publish(drive_msg)

        self.publish_heading_marker(target_angle)

        # --- RViz2 Modified Scan Visualization ---
        mod_scan = LaserScan()
        mod_scan.header.stamp = self.get_clock().now().to_msg()
        mod_scan.header.frame_id = msg.header.frame_id  # Inherit the exact frame from the raw scan
        
        # Calculate the new spatial boundaries of the cropped array
        mod_scan.angle_increment = angle_increment
        mod_scan.angle_min = msg.angle_min + (start_idx * angle_increment)
        mod_scan.angle_max = mod_scan.angle_min + (len(mutable_ranges) * angle_increment)
        
        # Inherit hardware parameters
        mod_scan.time_increment = msg.time_increment
        mod_scan.scan_time = msg.scan_time
        mod_scan.range_min = msg.range_min
        mod_scan.range_max = float(lookahead_limit) # Update max range to reflect your clip
        
        # Convert the NumPy array back to a standard Python list for the ROS 2 message
        mod_scan.ranges = mutable_ranges.tolist()
        
        # Publish the modified scan
        self.mod_scan_pub.publish(mod_scan)
    
    def publish_heading_marker(self, target_angle):
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = 'ego_racecar/base_link'
        marker.ns = 'heading_vector'
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD

        # Start the arrow at the center of the rear axle (base_link origin)
        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.0

        # Convert the calculated target_angle (yaw) into a quaternion
        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = math.sin(target_angle / 2.0)
        marker.pose.orientation.w = math.cos(target_angle / 2.0)

        # Scale configures the dimensions of the arrow
        marker.scale.x = 1.5  # Length (meters)
        marker.scale.y = 0.1  # Width
        marker.scale.z = 0.1  # Height

        # Set color to highly visible green
        marker.color.a = 1.0  # Alpha (opacity)
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0

        self.marker_pub.publish(marker)

        
    def odom_callback(self, msg):
        """
        Updates the current velocity from the Odometry topic.
        The forward speed of the car is represented by the linear x component.
        """
        self.current_velocity = msg.twist.twist.linear.x


def main(args=None):
    rclpy.init(args=args)

    dispar = CarDisparity()

    rclpy.spin(dispar)

    dispar.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()