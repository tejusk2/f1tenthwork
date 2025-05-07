# TODO instead of using discretized raceline, maybe just send in a polynomial
import pdb
import numpy as np
import os
import sys
import pickle
global BASEDIR
BASEDIR = os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
import matplotlib.pyplot as plt

import rclpy
from rclpy.node import Node
from time import time,sleep

from geometry_msgs.msg import PoseStamped, TransformStamped, PointStamped
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry, Path
from tf2_ros import TransformListener, Buffer
from tf2_ros.transform_broadcaster import TransformBroadcaster
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from autoware_auto_planning_msgs.msg import Trajectory, TrajectoryPoint

from scipy.interpolate import splprep, splev,CubicSpline,interp1d
from scipy.optimize import minimize


import tf_transformations
from math import cos,sin,atan2,degrees,radians,atan
from scipy.interpolate import splprep, splev,CubicSpline,interp1d
from builtin_interfaces.msg import Time

class StanleyController(Node):
    def __init__(self):
        super().__init__('stanley_controller')
        # TODO put this in ros_param
        self.map_frame = 'sim_map'

        self.last_error_ts = time()
        self.last_lateral_error = 0
        self.last_heading_error = 0

        # load assets
        with open(os.path.join(BASEDIR,'asset','stanley_gains.p'), 'rb') as f:
            vv = np.linspace(1.0,6.0,600)
            gains = pickle.load(f)
            self.lateral_gain =  interp1d(vv, np.clip(gains[:,0],0,1e5))
            self.dlateral_gain = interp1d(vv, np.clip(gains[:,1],0,1e5))
            self.heading_gain =  interp1d(vv, np.clip(gains[:,2],0,1e5))
            self.dheading_gain = interp1d(vv, np.clip(gains[:,3],0,1e5))

        # TF buffer and listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(Trajectory, '/planner_traj', self.traj_callback, 1)
        # TODO we the control should update at the same frequency as /odom, but use corrected
        # pose from localization, we need to check the rate of localizied pose publication
        # I'm not sure if we can accomplish this with lookup_transoform now
        # for now we just use 50Hz
        self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_callback, 1)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 1)
        # for visualization in rviz
        self.visual_control_pub = self.create_publisher(PointStamped, '/visual_control', 1)
        self.timer = self.create_timer(1/50, self.update_control)  # 50 Hz
        self.planner_traj = None
        self.odom = None

    def traj_callback(self, msg: Trajectory):
        self.planner_traj = msg
    def odom_callback(self, msg: Odometry):
        self.odom = msg

    def update_control(self):
        if (self.planner_traj is None or self.odom is None):
            self.get_logger().info('planner_traj and odom not ready')
            return
        try:
            t0 = time()
            # Lookup latest transform from global frame to base_link
            trans: TransformStamped = self.tf_buffer.lookup_transform(
                self.map_frame, 'ego_racecar/base_link', rclpy.time.Time())
            x = trans.transform.translation.x
            y = trans.transform.translation.y
            q = trans.transform.rotation
            _, _, heading = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
            # pose: x: forward, y:left, z:up
            # longitudinal speed
            vx = self.odom.twist.twist.linear.x
            # add in a slight lookahead distance
            lookahead = 0.2
            x_lookahead = x + cos(heading) * lookahead
            y_lookahead = y + sin(heading) * lookahead
            coord = np.array((x_lookahead, y_lookahead))

            # decode planner local path
            # find point closest to vehicle
            def decode(point):
                x = point.pose.position.x
                y = point.pose.position.y
                qx = point.pose.orientation.x
                qy = point.pose.orientation.y
                qz = point.pose.orientation.z
                qw = point.pose.orientation.w
                _, _, yaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
                speed = point.longitudinal_velocity_mps
                return (x,y,yaw,speed)

            # NOTE only use first 50 points, currently 25 is around the car location, publish before and after to ensure continuity
            traj = np.array([ decode(point) for point in self.planner_traj.points[:50] ])
            # find local info about track
            r = np.vstack([traj[:,0], traj[:,1]])
            uu = np.linspace(-24,25,50)
            raceline_u, u = splprep(r,u = uu, s=0)

            d_fun = lambda u: np.linalg.norm(np.array(splev(u, raceline_u)).flatten() - np.array(coord))
            res = minimize(d_fun, x0 = 0.0, tol = 1e-8)
            # closest point on ref path
            path_point = np.array(splev(res.x, raceline_u)).flatten()

            r = np.array(splev(res.x,   raceline_u, der=0))
            dr = np.array(splev(res.x,  raceline_u, der=1))
            ddr = np.array(splev(res.x, raceline_u, der=2))
            _norm = lambda x:np.linalg.norm(x)
            dr_norm = _norm(dr)
            # 1/R
            curvature = 1.0/(dr_norm**3/(dr_norm**2*_norm(ddr)**2 - np.sum(dr*ddr,axis=0)**2)**0.5)

            path_tangent = dr.flatten()
            path_orientation = atan2(path_tangent[1], path_tangent[0])
            path_to_car = (x_lookahead - path_point[0], y_lookahead - path_point[1])
            # positive error require negative steering (right) for correction
            lateral_error = np.cross(path_tangent/dr_norm, path_to_car).item()
            heading_error = (heading - path_orientation + np.pi) %(2*np.pi) - np.pi

            error_ts = time()
            d_lateral_error_dt = (lateral_error - self.last_lateral_error) / (error_ts - self.last_error_ts)
            d_heading_error_dt = (heading_error - self.last_heading_error) / (error_ts - self.last_error_ts)

            self.last_error_ts = time()
            self.last_lateral_error = lateral_error
            self.last_heading_error = heading_error

            target_yaw_rate = vx * curvature

            # apply gains found with pole placement in scripts/dynamics.py
            #vx_gain = np.clip(vx,1.0,6.0)
            #steering_feedback = self.lateral_gain(vx_gain) * lateral_error + self.dlateral_gain(vx_gain) * d_lateral_error_dt + self.heading_gain(vx_gain) * heading_error + self.dheading_gain(vx_gain) * d_heading_error_dt
            # slow speed
            steering_feedback = 0.5 * lateral_error + 0.0 * d_lateral_error_dt + 0.1 * heading_error + 0.1 * d_heading_error_dt
            #steering_feedback = 0.12 * lateral_error + 0.14 * d_lateral_error_dt + 0.3 * heading_error + 0.2 * d_heading_error_dt
            # use kinematic model for feed forward steering
            wheelbase = 0.32
            steering_feedforward = (path_orientation - heading)

            # "traditional" control
            #steering = (path_orientation - heading) - ( np.clip( lateral_error * self.Pfun(abs(speed)) , -radians(10), radians(10)))
            steering = steering_feedforward - steering_feedback
            steering = (steering+np.pi)%(2*np.pi) -np.pi
            #pdb.set_trace()

            # TODO dynamically do 3 pass alg
            target_speed = np.min([2.0, traj[int(res.x[0]),3] ])

            print(f'vx={vx:.1f} steering: {degrees(steering):.2f}\t lateral/dlateral: {lateral_error:.2f}/{d_lateral_error_dt:.2f}, heading/dheading: {heading_error:.2f}/{d_heading_error_dt:.2f} deg freq = {1/(time()-t0):.0f}')

            # publish command
            ackermann_msg = AckermannDriveStamped()
            ackermann_msg.header.frame_id = ''
            ackermann_msg.header.stamp = self.get_clock().now().to_msg()
            ackermann_msg.drive.steering_angle = steering
            ackermann_msg.drive.speed = target_speed
            self.drive_pub.publish(ackermann_msg)

            # publish debug visualization
            visual_msg = PointStamped()
            visual_msg.header.frame_id = self.map_frame
            visual_msg.header.stamp = self.get_clock().now().to_msg()
            visual_msg.point.x = path_point[0]
            visual_msg.point.y = path_point[1]
            visual_msg.point.z = 0.0
            self.visual_control_pub.publish(visual_msg)

        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().warn(f'Failed to get transform: {e}')

    def stop(self):
        # publish zero speed command
        ackermann_msg = AckermannDriveStamped()
        ackermann_msg.header.frame_id = ''
        ackermann_msg.header.stamp = self.get_clock().now().to_msg()
        ackermann_msg.drive.steering_angle = 0.0
        ackermann_msg.drive.speed = 0.0
        self.drive_pub.publish(ackermann_msg)
        self.get_logger().info('send stop command')
        return



def main(args=None):
    rclpy.init(args=args)
    node = StanleyController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

