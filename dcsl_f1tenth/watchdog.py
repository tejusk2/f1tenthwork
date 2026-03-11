import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
import time

class WatchdogNode(Node):
    def __init__(self):
        super().__init__('watchdog_node')
        self.subscription = self.create_subscription(
            AckermannDriveStamped,
            '/drive',
            self.drive_callback,
            10)
        self.publisher_ = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.timer = self.create_timer(0.1, self.timer_callback)  # Check every 0.5s
        self.last_drive_time = time.time()
        self.timeout = 0.5  # 1 second timeout
        self.stop_published = False

    def drive_callback(self, msg):
        self.last_drive_time = time.time()
        self.stop_published = False  # Reset flag when we receive a message

    def timer_callback(self):
        current_time = time.time()
        if current_time - self.last_drive_time > self.timeout:
            if not self.stop_published:
                self.get_logger().warn('No drive message received for {} seconds. Publishing stop command.'.format(self.timeout))
                stop_msg = AckermannDriveStamped()
                stop_msg.header.stamp = self.get_clock().now().to_msg()
                stop_msg.header.frame_id = 'base_link'
                stop_msg.drive.steering_angle = 0.0
                stop_msg.drive.speed = 0.0
                self.publisher_.publish(stop_msg)
                self.stop_published = True

def main(args=None):
    rclpy.init(args=args)
    watchdog_node = WatchdogNode()
    rclpy.spin(watchdog_node)
    watchdog_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()