import time

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32
from control_msgs.msg import Control


class LaneKeepingNode(Node):
    def __init__(self):
        super().__init__("lane_keeping_node")

        self.declare_parameter("subscribe_topic", "/lane/center_offset")
        self.declare_parameter("control_topic", "/control")

        self.declare_parameter("kp", 0.6)
        self.declare_parameter("throttle", 0.07)
        self.declare_parameter("max_steering", 1.0)
        self.declare_parameter("command_hz", 10.0)
        self.declare_parameter("offset_timeout_sec", 0.5)
        self.declare_parameter("debug_log", True)

        self.subscribe_topic = self.get_parameter("subscribe_topic").value
        self.control_topic = self.get_parameter("control_topic").value

        self.kp = float(self.get_parameter("kp").value)
        self.throttle = float(self.get_parameter("throttle").value)
        self.max_steering = float(self.get_parameter("max_steering").value)
        self.command_hz = float(self.get_parameter("command_hz").value)
        self.offset_timeout_sec = float(self.get_parameter("offset_timeout_sec").value)
        self.debug_log = bool(self.get_parameter("debug_log").value)

        self.latest_offset = 0.0
        self.latest_offset_time = 0.0

        self.publisher = self.create_publisher(
            Control,
            self.control_topic,
            10,
        )

        self.subscription = self.create_subscription(
            Float32,
            self.subscribe_topic,
            self.offset_callback,
            10,
        )

        timer_period = 1.0 / self.command_hz
        self.timer = self.create_timer(timer_period, self.publish_control)

        self.get_logger().info(
            f"Lane keeping node started. subscribe={self.subscribe_topic}, publish={self.control_topic}"
        )

    def offset_callback(self, msg):
        self.latest_offset = float(msg.data)
        self.latest_offset_time = time.time()

    def publish_control(self):
        now = time.time()
        offset_age = now - self.latest_offset_time

        control = Control()

        if self.latest_offset_time == 0.0 or offset_age > self.offset_timeout_sec:
            control.steering = 0.0
            control.throttle = 0.0

            if self.debug_log:
                self.get_logger().warning(
                    "No recent lane offset. Send stop command."
                )

            self.publisher.publish(control)
            return

        steering = -self.kp * self.latest_offset
        steering = self.clamp(steering, -self.max_steering, self.max_steering)

        control.steering = float(steering)
        control.throttle = float(self.throttle)

        self.publisher.publish(control)

        if self.debug_log:
            self.get_logger().info(
                "offset={:.3f}, steering={:.3f}, throttle={:.3f}".format(
                    self.latest_offset,
                    control.steering,
                    control.throttle,
                )
            )

    @staticmethod
    def clamp(value, min_value, max_value):
        return max(min_value, min(max_value, value))


def main(args=None):
    rclpy.init(args=args)

    node = LaneKeepingNode()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()