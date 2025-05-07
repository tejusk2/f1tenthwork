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

class MppiController(Node):
    def __init__(self):
        super().__init__('mppi_controller')
        # TODO put this in ros_param
        self.map_frame = 'sim_map'

        self.last_steering = 0
        self.last_ts = time()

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
        self.visual_pub = self.create_publisher(Path, '/visual_mppi', 1)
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
            vy = self.odom.twist.twist.linear.y
            yaw_rate = self.odom.twist.twist.angular.z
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
            def get_interpolated_traj_point(traj, x, guess):
                min_dist = 1e9
                before = 0
                after = 0
                for i in range(max(0,guess-5), min(guess+5, len(traj)-1)):
                    this_dist = (traj[i,0] - x[0])**2 + (traj[i,1] - x[1])**2 + (traj[i+1,0] - x[0])**2 + (traj[i+1,1] - x[1])**2
                    if (this_dist < min_dist):
                        before = i
                        after = i+1
                        min_dist = this_dist
                #interpolate
                # let before = A, after = B, x(car state) = P
                # t = AB dot AP / |AB|^2
                AB = (traj[i+1,0] - traj[i,0], traj[i+1,1] - traj[i,1])
                AP = (x[0] - traj[i,0], x[1] - traj[i,1])
                t = AB[0]*AP[0] + AB[1]*AP[1] / (AB[0]**2 + AB[1]**2)
                retval = traj[i]*t + traj[i+1]*(1-t)

                return retval ,before

            # parameters
            params = {'mu': 1.0489, 'C_Sf': 4.718, 'C_Sr': 5.4562, 'lf': 0.15875, 'lr': 0.17145, 'h': 0.074, 'm': 3.74, 'I': 0.04712, 's_min': -0.4189, 's_max': 0.4189, 'sv_min': -3.2, 'sv_max': 3.2, 'v_switch': 7.319, 'a_max': 9.51, 'v_min':-5.0, 'v_max': 20.0, 'width': 0.31, 'length': 0.58}
            m = params['m'] # mass of vehicle
            C_Sf = params['C_Sf']
            C_Sr = params['C_Sr']
            lf = params['lf']
            lr = params['lr']
            Iz = params['I']
            g = 9.81
            mu = params['mu']
            h = params['h']

            dt = self.dt = 0.05
            T = self.horizon = 20
            m = self.m = 2
            n = self.n = 7
            self.u_noise_scale = np.array([0.5,8])
            self.samples = 100
            self.temperature = 1.0 # larger it is, harder the softmax
            # state x: [x, y, steering, vx, heading, yaw_rate, slip_angle]
            #           0  1    2        3   4          5             6
            # control u: [ steering_rate, ax]
            sample_vec = []
            cost_vec = []
            u_vec = []
            u_ref = np.zeros((T,m))
            u_ref[:,1] = 1.0

            if (vx > 0.5):
                x0 = np.array([x,y, self.last_steering, vx, heading, yaw_rate, atan(vy/vx)])
            else:
                x0 = np.array([x,y, self.last_steering, vx, heading, 0, 0])

            initial_traj_index_guess = 25
            for i in range(self.samples):
                # random sample
                u = u_ref + np.random.randn(T,2) * self.u_noise_scale
                u_vec.append(u)
                # rollout traj
                state_traj = [x0]
                for t in range(T):
                    x = state_traj[-1]
                    if (x[3] < 0.5):
                        # kinematic bicycle
                        f = np.array([x[3]*np.cos(x[4]),
                             x[3]*np.sin(x[4]),
                             u[t,0],
                             u[t,1],
                             x[3]/(lf+lr)*np.tan(x[2]),
                             0,
                             0])
                    else:
                        # dynamic bicycle
                        f = np.array([x[3]*np.cos(x[6] + x[4]),
                            x[3]*np.sin(x[6] + x[4]),
                            u[t,0],
                            u[t,1],
                            x[5],
                            -mu*m/(x[3]*Iz*(lr+lf))*(lf**2*C_Sf*(g*lr-u[t,1]*h) + lr**2*C_Sr*(g*lf + u[t,1]*h))*x[5] \
                                +mu*m/(Iz*(lr+lf))*(lr*C_Sr*(g*lf + u[t,1]*h) - lf*C_Sf*(g*lr - u[t,1]*h))*x[6] \
                                +mu*m/(Iz*(lr+lf))*lf*C_Sf*(g*lr - u[t,1]*h)*x[2],
                            (mu/(x[3]**2*(lr+lf))*(C_Sr*(g*lf + u[t,1]*h)*lr - C_Sf*(g*lr - u[t,1]*h)*lf)-1)*x[5] \
                                -mu/(x[3]*(lr+lf))*(C_Sr*(g*lf + u[t,1]*h) + C_Sf*(g*lr-u[t,1]*h))*x[6] \
                                +mu/(x[3]*(lr+lf))*(C_Sf*(g*lr-u[t,1]*h))*x[2]])
                    newx = x + f * dt
                    state_traj.append(newx)
                # find cost
                guess = initial_traj_index_guess
                cost = 0
                for t in range(1,T+1):
                    x = state_traj[t]
                    traj_point, guess = get_interpolated_traj_point( traj, x, guess)
                    # lateral error, heading error, progress
                    # dx**2 + dy**2 + dvx**2 + wrap(d_yaw)**2
                    cost += (traj_point[0] - x[0])**2 + (traj_point[1] - x[1])**2 + (traj_point[3] - x[3])**2 + (traj_point[2] - x[4])**2
                    cost += 0.01*(u[t-1,0]**2 + u[t-1,1]**2)
                cost -= guess - initial_traj_index_guess
                cost_vec.append(cost)

            # synthesize control
            cost_min = np.min(cost_vec)
            cost_mean = np.mean(cost_vec-cost_min)
            weight_vec = np.exp(- (cost_vec - cost_min)/cost_mean / self.temperature)
            weight_vec /= np.sum(weight_vec)
            # check this
            synthesized_control = np.sum(weight_vec.reshape(-1,1,1) * np.array(u_vec),axis=0)

            steering = self.last_steering + (time() - self.last_ts)*synthesized_control[0,0]
            target_speed = vx + (time() - self.last_ts)*synthesized_control[0,1]
            self.get_logger().info(f'steering: {degrees(steering):.2f}, speed: {target_speed:.2f}')

            self.last_steering = steering
            self.last_ts = time()
            # publish command
            ackermann_msg = AckermannDriveStamped()
            ackermann_msg.header.frame_id = ''
            ackermann_msg.header.stamp = self.get_clock().now().to_msg()
            ackermann_msg.drive.steering_angle = steering
            ackermann_msg.drive.speed = target_speed
            self.drive_pub.publish(ackermann_msg)

            # publish debug visualization
            # simulate control
            # rollout traj
            state_traj = [x0]
            for t in range(T):
                x = state_traj[-1]
                if (x[3] < 0.5):
                    # kinematic bicycle
                    f = np.array([x[3]*np.cos(x[4]),
                         x[3]*np.sin(x[4]),
                         u[t,0],
                         u[t,1],
                         x[3]/(lf+lr)*np.tan(x[2]),
                         0,
                         0])
                else:
                    # dynamic bicycle
                    f = np.array([x[3]*np.cos(x[6] + x[4]),
                        x[3]*np.sin(x[6] + x[4]),
                        u[t,0],
                        u[t,1],
                        x[5],
                        -mu*m/(x[3]*Iz*(lr+lf))*(lf**2*C_Sf*(g*lr-u[t,1]*h) + lr**2*C_Sr*(g*lf + u[t,1]*h))*x[5] \
                            +mu*m/(Iz*(lr+lf))*(lr*C_Sr*(g*lf + u[t,1]*h) - lf*C_Sf*(g*lr - u[t,1]*h))*x[6] \
                            +mu*m/(Iz*(lr+lf))*lf*C_Sf*(g*lr - u[t,1]*h)*x[2],
                        (mu/(x[3]**2*(lr+lf))*(C_Sr*(g*lf + u[t,1]*h)*lr - C_Sf*(g*lr - u[t,1]*h)*lf)-1)*x[5] \
                            -mu/(x[3]*(lr+lf))*(C_Sr*(g*lf + u[t,1]*h) + C_Sf*(g*lr-u[t,1]*h))*x[6] \
                            +mu/(x[3]*(lr+lf))*(C_Sf*(g*lr-u[t,1]*h))*x[2]])
                newx = x + f * dt
                state_traj.append(newx)

            # Convert to nav_msgs/Path
            path_msg = Path()
            path_msg.header.frame_id = self.map_frame
            path_msg.header.stamp = self.get_clock().now().to_msg()
            for state in state_traj:
                pose = PoseStamped()
                pose.header = path_msg.header
                pose.pose.position.x = state[0]
                pose.pose.position.y = state[1]
                pose.pose.position.z = 0.0
                pose.pose.orientation.w = 1.0  # Default orientation
                path_msg.poses.append(pose)
            self.visual_pub.publish(path_msg)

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

def wrap(x):
    return (x + np.pi) % (2*np.pi) - np.pi





def main(args=None):
    rclpy.init(args=args)
    node = MppiController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

