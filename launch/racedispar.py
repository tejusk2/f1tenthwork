from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    ld = LaunchDescription()

    # Disparity Extender Node
    car_dispar_node = Node(
        package='dcsl_f1tenth',
        executable='car_dispar',
        name='car_dispar',
        output='screen'
    )

    # Watchdog Node
    watchdog_node = Node(
        package='dcsl_f1tenth',
        executable='watchdog',
        name='watchdog_node',
        output='screen'
    )

    ld.add_action(car_dispar_node)
    ld.add_action(watchdog_node)

    return ld