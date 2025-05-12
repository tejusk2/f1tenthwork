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
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from time import time,sleep

from geometry_msgs.msg import PoseStamped, TransformStamped, PointStamped, PoseWithCovarianceStamped
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformListener, Buffer
from tf2_ros.transform_broadcaster import TransformBroadcaster
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from autoware_auto_planning_msgs.msg import Trajectory, TrajectoryPoint

from scipy.interpolate import splprep, splev,CubicSpline,interp1d
from scipy.optimize import minimize


import tf_transformations
from math import cos,sin,atan2,degrees,radians,atan,isnan
from scipy.interpolate import splprep, splev,CubicSpline,interp1d
from builtin_interfaces.msg import Time
from VipPathOptimization.MapTrack import MapTrack
import bisect

from TimeUtil import TimeUtil
tu = TimeUtil(True)
DEBUG = True

class StanleyController(Node):
    def __init__(self):
        super().__init__('stanley_controller')
        # TODO put this in ros_param
        self.map_frame = 'sim_map'

        self.last_error_ts = time()
        self.last_lateral_error = 0
        self.last_heading_error = 0
        # load assets
        with open(os.path.join(BASEDIR,'asset/track.p'), 'rb') as f:
            self.track = pickle.load(f)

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
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos
        )
        self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_callback, 1)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.initial_pose_callback,1)

        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 1)
        # for visualization in rviz
        self.visual_control_pub = self.create_publisher(PointStamped, '/visual_control', 1)
        # for visualizing planned path in rviz
        self.visual_path_pub = self.create_publisher(Path, '/visual_path', 1)
        self.timer = self.create_timer(1/20, self.update_control)  # 50 Hz
        self.planner_traj = None
        self.odom = None
        self.scan = None
        self.guess_s = None

        if (DEBUG):
            self.fig, self.ax = plt.subplots()
            self.fig_lines = None
            self.ax.set_aspect('equal', adjustable='datalim')
        self.debug_dict = {'lateral':[], 'dlateral':[],'heading':[],'dheading':[]}

    def scan_callback(self, msg: LaserScan):
        self.scan = msg
    def odom_callback(self, msg: Odometry):
        self.odom = msg
    def initial_pose_callback(self, msg:PoseWithCovarianceStamped):
        x,y,heading,vx,vy,yaw_rate = self.get_current_states()
        self.guess_s = self.initial_guess((x,y))

    def get_current_states(self):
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
        vy = self.odom.twist.twist.linear.y
        yaw_rate = self.odom.twist.twist.angular.z
        return x,y,heading,vx,vy,yaw_rate

    def publish_planned_path(self, min_idx):
        tu.s('gather')
        N = self.track.r.shape[0]
        lookahead_steps = 40
        if (min_idx + lookahead_steps > self.track.r.shape[0]):
            remain = lookahead_steps - (self.track.r.shape[0] - min_idx) + 1
            xx = np.hstack([ self.track.r[min_idx:-1,0], self.track.r[:remain,0] ])
            yy = np.hstack([ self.track.r[min_idx:-1,1], self.track.r[:remain,1] ])
            vv = np.hstack([ self.track.vv[min_idx:-1], self.track.vv[:remain] ])
            hh = np.hstack([ self.track.raceline_headings[min_idx:-1], self.track.raceline_headings[:remain] ])
            traj = np.vstack([xx,yy,hh, vv]).T
        else:
            xx = self.track.r[min_idx:min_idx+lookahead_steps,0]
            yy = self.track.r[min_idx:min_idx+lookahead_steps,1]
            vv = self.track.vv[min_idx:min_idx+lookahead_steps]
            hh = self.track.raceline_headings[min_idx:min_idx+lookahead_steps]
            traj = np.vstack([xx,yy,hh, vv]).T
        tu.e('gather')
        # Convert to nav_msgs/Path
        path_msg = Path()
        path_msg.header.frame_id = self.map_frame
        path_msg.header.stamp = self.get_clock().now().to_msg()
        def traj_to_pose(traj_point):
            px, py, heading, speed = traj_point
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = px
            pose.pose.position.y = py
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0  # Default orientation
            return pose
        path_msg.poses = [traj_to_pose(p) for p in traj]
        self.visual_path_pub.publish(path_msg)

    def adjust_path(self, s):
        scan = self.scan
        angles = np.linspace(scan.angle_min, scan.angle_max, len(scan.ranges))
        ranges = np.array(scan.ranges)
        mask = np.isfinite(ranges)
        ranges = ranges[mask]; angles = angles[mask]
        xx = ranges * np.cos(angles)
        yy = ranges * np.sin(angles)
        points = np.stack((xx, yy), axis=1)
        left_idx = np.argmin(np.abs(angles - np.pi / 2))
        right_idx = np.argmin(np.abs(angles + np.pi / 2))
        assert(left_idx > right_idx)
        # biggest jump, as presume this to be when scan jumps from left to right boundary
        gap_threshold = 0.5
        gap = np.linalg.norm(np.diff(points,axis=0),axis=1)
        max_gap_idx = np.argmax(gap)

        right_gap = np.roll(gap, -right_idx)
        right_end_idx = np.argmax(right_gap > gap_threshold)
        if (right_end_idx == 0):
            right_end_idx = (max_gap_idx - right_idx)%len(gap)
        right_boundary = np.roll(points,-right_idx, axis=0)[:right_end_idx-1]

        left_gap = np.roll(gap[::-1], -len(gap)+left_idx)
        left_end_idx = np.argmax(left_gap > gap_threshold)
        if (left_end_idx == 0):
            left_end_idx = ( - max_gap_idx + left_idx)%len(gap)
        left_boundary = np.roll(points[::-1], -len(gap)+left_idx, axis=0)[:left_end_idx]
        '''
        pdb.set_trace()
        plt.plot(points[:,0], points[:,1])
        plt.plot(left_boundary[:,0], left_boundary[:,1], 'ro')
        plt.plot(right_boundary[:,0], right_boundary[:,1], 'go')
        plt.show()
        '''
        if (DEBUG):
            if (self.fig_lines is None):
                self.fig_lines = []
                self.fig_lines.append( self.ax.plot(points[:,0], points[:,1], '*')[0] )
                self.fig_lines.append( self.ax.plot(left_boundary[:,0], left_boundary[:,1], 'ro')[0] )
                self.fig_lines.append( self.ax.plot(right_boundary[:,0], right_boundary[:,1], 'go')[0] )
            else:
                self.fig_lines[0].set_data(points[:,0], points[:,1] )
                self.fig_lines[1].set_data(left_boundary[:,0], left_boundary[:,1] )
                self.fig_lines[2].set_data(right_boundary[:,0], right_boundary[:,1] )
            self.ax.relim()
            self.ax.autoscale_view()
            plt.draw()
            plt.pause(0.001)




    def update_control(self):
        if (self.odom is None):
            self.get_logger().info('odom not ready')
            return
        if (self.scan is None):
            self.get_logger().info('scan not ready')
            return
        try:
            tu.s()
            tu.s('prep')
            t0 = time()
            x,y,heading,vx,vy,yaw_rate = self.get_current_states()
            # add in a slight lookahead distance
            lookahead = 0.2
            x_lookahead = x + cos(heading) * lookahead
            y_lookahead = y + sin(heading) * lookahead
            coord = np.array((x_lookahead, y_lookahead))
            tu.e('prep')

            tu.s('path')
            if (self.guess_s is None):
                self.guess_s = self.initial_guess(coord)

            d_fun = lambda u: np.linalg.norm(np.array(splev(u%self.track.raceline_len_m, self.track.raceline_s)).flatten() - np.array(coord))
            res = minimize(d_fun, x0 = self.guess_s, tol = 1e-5)
            self.guess_s = car_s = res.x[0] % self.track.raceline_len_m

            # adjust path for laser scan
            adjusted_path = self.adjust_path(car_s)


            # closest point on ref path
            path_point = np.array(splev(car_s, self.track.raceline_s)).flatten()

            r =   np.array(splev(car_s,   self.track.raceline_s, der=0))
            dr =  np.array(splev(car_s,  self.track.raceline_s, der=1))
            ddr = np.array(splev(car_s, self.track.raceline_s, der=2))
            _norm = lambda x:np.linalg.norm(x)
            dr_norm = _norm(dr)
            # 1/R
            curvature = 1.0/(dr_norm**3/(dr_norm**2*_norm(ddr)**2 - np.sum(dr*ddr,axis=0)**2)**0.5)
            tu.e('path')

            tu.s('control')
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
            #steering_feedback = 0.0 * lateral_error + 0.0 * d_lateral_error_dt + 0.2 * heading_error + 0.0 * d_heading_error_dt
            steering_feedback = 0.3 * lateral_error + 0.00 * d_lateral_error_dt + 0.3 * heading_error + 0.0 * d_heading_error_dt
            # use kinematic model for feed forward steering
            wheelbase = 0.32
            steering_feedforward = (path_orientation - heading)

            # "traditional" control
            #steering = (path_orientation - heading) - ( np.clip( lateral_error * self.Pfun(abs(speed)) , -radians(10), radians(10)))
            steering = steering_feedforward - steering_feedback
            steering = (steering+np.pi)%(2*np.pi) -np.pi
            tu.e('control')

            # TODO dynamically do 3 pass alg
            target_speed = float(self.track.raceline_speed_s(car_s))
            target_speed = min(2.0,target_speed)


            print(f'vx={vx:.1f} steering: {degrees(steering):.2f}\t lateral/dlateral: {lateral_error:.2f}/{d_lateral_error_dt:.2f}, heading/dheading: {heading_error:.2f}/{d_heading_error_dt:.2f} deg freq = {1/(time()-t0):.0f} {target_speed}')
            self.debug_dict['lateral'].append(lateral_error)
            self.debug_dict['dlateral'].append(d_lateral_error_dt)
            self.debug_dict['heading'].append(heading_error)
            self.debug_dict['dheading'].append(d_heading_error_dt)


            tu.s('publish ctrl')
            # publish command
            ackermann_msg = AckermannDriveStamped()
            ackermann_msg.header.frame_id = ''
            ackermann_msg.header.stamp = self.get_clock().now().to_msg()
            ackermann_msg.drive.steering_angle = steering
            ackermann_msg.drive.speed = target_speed
            self.drive_pub.publish(ackermann_msg)
            tu.e('publish ctrl')

            # publish debug visualization
            tu.s('publish debug')
            visual_msg = PointStamped()
            visual_msg.header.frame_id = self.map_frame
            visual_msg.header.stamp = self.get_clock().now().to_msg()
            visual_msg.point.x = path_point[0]
            visual_msg.point.y = path_point[1]
            visual_msg.point.z = 0.0
            self.visual_control_pub.publish(visual_msg)
            tu.e('publish debug')

            ss = np.linspace(0,self.track.raceline_len_m,self.track.discretized_raceline_len)
            self.publish_planned_path(bisect.bisect_left(ss,self.guess_s))
            tu.e()


        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().warn(f'Failed to get transform: {e}')

    def initial_guess(self,coord):
        ss = np.linspace(0,self.track.raceline_len_m,self.track.discretized_raceline_len)
        r0 = coord
        dist_vec = np.linalg.norm(self.track.r - r0, axis=1)
        idx = np.argmin(dist_vec)
        return ss[idx]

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
    try:
        rclpy.spin(node)
    except (RuntimeError, KeyboardInterrupt):
        tu.summary()
        plt.plot(node.debug_dict['lateral'], label='lateral')
        plt.plot(node.debug_dict['dlateral'], label='dlateral')
        plt.plot(node.debug_dict['heading'], label='heading')
        plt.plot(node.debug_dict['dheading'], label='dheading')
        plt.legend()
        plt.show()

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

