from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    """
    NOTE: run the sim first then launch this
    
    ros2 launch tb3_pushing collect.launch.py
    """
    pkg_share = get_package_share_directory("tb3_pushing")
    collector_cfg = os.path.join(pkg_share, "config", "collector.yaml")

    teleop_node = Node(
        package="tb3_pushing",
        executable="teleop_keyboard_node",
        name="teleop_keyboard",
        output="screen",
        parameters=[collector_cfg],
        prefix="xterm -e",  # need own terminal for teleop
    )

    recorder_node = Node(
        package="tb3_pushing",
        executable="episode_recorder_node",
        name="episode_recorder",
        output="screen",
        parameters=[collector_cfg],
    )

    return LaunchDescription([
        teleop_node,
        recorder_node,
    ])
