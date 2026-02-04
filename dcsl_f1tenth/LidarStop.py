import rclpy
import time
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped

class LidarStop(Node):
    def __init__(self):
        super().__init__('laser_guide')
        #subscription section
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.listener_callback,
            10)
        self.subscription  # prevent unused variable warning
        self._last_log_time = 0.0

        #publisher section
        self.publisher_ = self.create_publisher(AckermannDriveStamped, '/drive', 10)


    def listener_callback(self, msg):
        ranges = np.array(msg.ranges)
        if len(ranges) == 0:
            return

        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        xs = (ranges[valid] * np.cos(angles[valid])) if valid.any() else np.array([])
        ys = (ranges[valid] * np.sin(angles[valid])) if valid.any() else np.array([])

        max_pts = 3000
        # If more points than max, subsample for speed
        if xs.size > max_pts:
            idx = np.linspace(0, xs.size - 1, max_pts, dtype=int)
            xs = xs[idx]
            ys = ys[idx]
        # Build points

        #calc front distance
        now = time.time()
        valid_idx = np.where(valid)[0] #choose a valid range of indices
        if valid_idx.size == 0: #return if none
            return
        front_idx = valid_idx[np.argmin(np.abs(angles[valid_idx]))] #find the angle closest to 0
        r = ranges[front_idx] #use this range as the distance
        #driving logic
        drive_msg = AckermannDriveStamped()
        # Populate the message header with the current time.
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'  # Or the appropriate frame for your robot

        # Populate the drive command with the calculated values.
        drive_msg.drive.steering_angle = float(0)
        if r < 0.7:
            drive_msg.drive.speed = float(0)
        else:
            drive_msg.drive.speed = float(-0.5)

        # Publish the message.
        self.publisher_.publish(drive_msg)

        #rate limiter for logging
        if now - self._last_log_time >= 0.5:
            self.get_logger().info(f'front dist: r={r:.3f}')
            self._last_log_time = now


def main(args=None):
    rclpy.init(args=args)

    lidarstop = LidarStop()

    rclpy.spin(lidarstop)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    lidarstop.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()