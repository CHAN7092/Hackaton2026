from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def get_vehicle_config_path():
    for base_path in Path(__file__).resolve().parents:
        candidate = base_path / 'src' / 'config' / 'vehicle_config.yaml'
        if candidate.exists():
            return str(candidate)
    return '/home/topst/D-Racer/src/config/vehicle_config.yaml'


def get_default_ufld_dir():
    for base_path in Path(__file__).resolve().parents:
        candidate = base_path / 'src' / 'lane' / 'ufld'
        if candidate.exists():
            return str(candidate)
    return '/home/topst/D-Racer/src/lane/ufld'


def get_default_model_path():
    for base_path in Path(__file__).resolve().parents:
        candidate = base_path / 'src' / 'lane' / 'model' / 'tusimple_18.pth'
        if candidate.exists():
            return str(candidate)
    return '/home/topst/D-Racer/src/lane/model/tusimple_18.pth'


def generate_launch_description():
    vehicle_config_path = get_vehicle_config_path()

    ufld_dir = LaunchConfiguration('ufld_dir')
    model_path = LaunchConfiguration('model_path')
    throttle = LaunchConfiguration('throttle')
    kp = LaunchConfiguration('kp')

    return LaunchDescription([
        DeclareLaunchArgument(
            'ufld_dir',
            default_value=get_default_ufld_dir(),
            description='Path to Ultra-Fast-Lane-Detection repository',
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value=get_default_model_path(),
            description='Path to tusimple_18.pth model file',
        ),
        DeclareLaunchArgument(
            'throttle',
            default_value='0.0',
            description='Default throttle for lane keeping. Start with 0.0 for safety.',
        ),
        DeclareLaunchArgument(
            'kp',
            default_value='0.4',
            description='P gain for lane keeping steering control.',
        ),

        Node(
            package='camera',
            executable='camera_node',
            name='camera_node',
            output='screen',
            parameters=[
                {
                    'vehicle_config_file': vehicle_config_path,
                },
            ],
        ),

        Node(
            package='control',
            executable='control_node',
            name='control_node',
            output='screen',
            parameters=[
                {
                    'use_joystick_control': False,
                    'vehicle_config_file': vehicle_config_path,
                },
            ],
        ),

        Node(
            package='joystick',
            executable='joystick_node',
            name='gamepad_publisher',
            output='screen',
            parameters=[
                {
                    'calibration_mode': False,
                    'vehicle_config_file': vehicle_config_path,
                },
            ],
        ),

        Node(
            package='battery',
            executable='battery_node',
            name='battery_node',
            output='screen',
        ),

        Node(
            package='lane',
            executable='lane_detection_node',
            name='lane_detection_node',
            output='screen',
            parameters=[
                {
                    'subscribe_topic': '/camera/image/compressed',
                    'publish_topic': '/lane/center_offset',
                    'ufld_dir': ufld_dir,
                    'model_path': model_path,
                    'device': 'cpu',
                    'debug_log': True,
                },
            ],
        ),

        Node(
            package='lane',
            executable='lane_keeping_node',
            name='lane_keeping_node',
            output='screen',
            parameters=[
                {
                    'subscribe_topic': '/lane/center_offset',
                    'control_topic': '/control',
                    'kp': kp,
                    'throttle': throttle,
                    'debug_log': True,
                },
            ],
        ),
    ])