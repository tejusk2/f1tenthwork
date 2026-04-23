from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'dcsl_f1tenth'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'VipPathOptimization'), glob('dcsl_f1tenth/VipPathOptimization/*.p')),
        (os.path.join('share', package_name, 'VipPathOptimization'), glob('dcsl_f1tenth/VipPathOptimization/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nick',
    maintainer_email='nickzhang@gatech.edu',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'local_planner = dcsl_f1tenth.local_planner:main',
            'pure_pursuit_controller = dcsl_f1tenth.pure_pursuit_controller:main',
            'stanley_controller = dcsl_f1tenth.stanley_controller:main',
            'vicon = dcsl_f1tenth.vicon:main',
            'odometry_validation = dcsl_f1tenth.odometry_validation:main',
            'laser_guide = dcsl_f1tenth.LidarStop:main',
            'turn_left = dcsl_f1tenth.turn_left:main',
            'disparity_extender = dcsl_f1tenth.disparityExtender:main',
            'watchdog = dcsl_f1tenth.watchdog:main',
            'mapless_planner = dcsl_f1tenth.maplessPlanner:main',
            'car_dispar = dcsl_f1tenth.carDisparity:main',
            'map_dispar = dcsl_f1tenth.mapDispar:main',
            'offline_stanley = dcsl_f1tenth.offline_stanley:main',
            'initial_pose_publisher = dcsl_f1tenth.initial_pose_publisher:main',
            'global_path_visualizer = dcsl_f1tenth.global_path_visualizer:main',
            'car_stanley = dcsl_f1tenth.car_stanley:main'
        ],
    },
)
