from io import BytesIO
from pathlib import Path

from PIL import Image

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32

from .ufld_wrapper import UFLDWrapper


class LaneDetectionNode(Node):
    def __init__(self):
        super().__init__("lane_detection_node")

        package_root = Path(__file__).resolve().parents[1]

        self.declare_parameter("subscribe_topic", "/camera/image/compressed")
        self.declare_parameter("publish_topic", "/lane/center_offset")

        self.declare_parameter("ufld_dir", str(package_root / "ufld"))
        self.declare_parameter("model_path", str(package_root / "model" / "tusimple_18.pth"))

        self.declare_parameter("dataset", "Tusimple")
        self.declare_parameter("backbone", "18")
        self.declare_parameter("griding_num", 100)
        self.declare_parameter("num_lanes", 4)
        self.declare_parameter("device", "cpu")

        self.declare_parameter("debug_log", True)

        self.subscribe_topic = self.get_parameter("subscribe_topic").value
        self.publish_topic = self.get_parameter("publish_topic").value
        self.debug_log = self.get_parameter("debug_log").value

        self.wrapper = UFLDWrapper(
            ufld_dir=self.get_parameter("ufld_dir").value,
            model_path=self.get_parameter("model_path").value,
            dataset=self.get_parameter("dataset").value,
            backbone=self.get_parameter("backbone").value,
            griding_num=self.get_parameter("griding_num").value,
            num_lanes=self.get_parameter("num_lanes").value,
            device=self.get_parameter("device").value,
        )

        self.publisher = self.create_publisher(
            Float32,
            self.publish_topic,
            10,
        )

        self.subscription = self.create_subscription(
            CompressedImage,
            self.subscribe_topic,
            self.image_callback,
            10,
        )

        self.get_logger().info(
            f"Lane detection node started. subscribe={self.subscribe_topic}, publish={self.publish_topic}"
        )

    def image_callback(self, msg):
        try:
            image = Image.open(BytesIO(bytes(msg.data)))
            result = self.wrapper.infer(image)

            offset_msg = Float32()
            offset_msg.data = float(result.center_offset)

            self.publisher.publish(offset_msg)

            if self.debug_log:
                latency = result.latency_ms
                self.get_logger().info(
                    "offset={:.3f}, inference={:.1f}ms, total={:.1f}ms".format(
                        result.center_offset,
                        latency["inference"],
                        latency["total"],
                    )
                )

        except Exception as e:
            self.get_logger().warning(f"Lane detection failed: {e}")


def main(args=None):
    rclpy.init(args=args)

    node = LaneDetectionNode()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()