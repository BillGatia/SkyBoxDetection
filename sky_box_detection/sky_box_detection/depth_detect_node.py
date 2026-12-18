"""从摄像头或 ROS 2 彩色话题获取画面，发布 YOLO 相对深度图。"""

from pathlib import Path

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from ultralytics import YOLO
from ultralytics.utils.plotting import colorize_depth

from sky_box_detection.image_messages import decode_image, encode_image

DEFAULT_WEIGHTS = "yolo26n-depth.pt"


def relative_depth_image(depth):
    """按帧映射有效深度，最近为 0，最远为 255。"""
    image = np.zeros(depth.shape, dtype=np.uint8)
    valid = np.isfinite(depth) & (depth > 0)
    values = depth[valid]
    if values.size:
        nearest, farthest = values.min(), values.max()
        if farthest > nearest:
            relative = (values - nearest) / (farthest - nearest)
            image[valid] = np.rint(relative * 255).astype(np.uint8)
    return image


class DepthDetectNode(Node):
    def __init__(self):
        super().__init__("depth_detect_node")
        self.cap = None
        self.timer = None
        self.image_sub = None
        self.depth_pub = self.create_publisher(Image, "/camera/depthinfo", 1)

    def start(self):
        input_topic = self.declare_parameter(
            "input_image_topic", "",
            ParameterDescriptor(description="bgr8 输入话题，留空时使用 USB 摄像头", read_only=True),
        ).value
        camera = self.declare_parameter(
            "camera", 0,
            ParameterDescriptor(description="USB 摄像头编号", read_only=True),
        ).value
        weights = self.declare_parameter(
            "weights", DEFAULT_WEIGHTS,
            ParameterDescriptor(description="本地深度模型权重路径", read_only=True),
        ).value
        if weights != DEFAULT_WEIGHTS:
            path = Path(weights).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"找不到本地模型权重：{path}")
            weights = str(path.resolve())
        try:
            self.model = YOLO(weights)
        except (ConnectionError, OSError) as exc:
            raise RuntimeError(
                f"无法加载模型 {weights}：{exc}。"
                "如果下载失败，请用 --ros-args -p weights:=/绝对路径/yolo26n-depth.pt 指定本地权重。"
            ) from exc
        if input_topic:
            self.image_sub = self.create_subscription(Image, input_topic, self.receive_image, 1)
            return

        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 {camera}，请检查连接、编号和设备占用。")

        #相机不支持720*480时，会报错：global cap_v4l.cpp:1050 tryIoctl VIDEOIO(V4L2:/dev/video0): select() timeout。同时程序ok, frame = self.cap.read()里，ok会false，frame会None。
        #解决方案：v4l2-ctl -d /dev/video0 -D --list-formats-ext查看支持的格式。
        # self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640) 
        # self.cap.set(cv2.CAP_PROP_FPS, 10.0)
        self.timer = self.create_timer(1.0 / 30.0, self.process_frame)

    def process_frame(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("无法读取摄像头画面。")
        stamp = self.get_clock().now().to_msg()
        result, depth, relative = self.publish_depth(frame, stamp)

        cv2.imshow("Depth overlay", result.plot())
        cv2.imshow("Depth map (warm colors)", colorize_depth(depth, cmap="spectral"))
        cv2.imshow(
            "Depth map (0-20 m)",
            colorize_depth(depth, vmin=0.0, vmax=20.0, cmap="inferno", mode="metric"),
        )
        cv2.imshow("Camera", frame)
        self.show_relative_depth(relative)

    def show_relative_depth(self, relative):
        cv2.imshow("Relative depth map", relative)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            rclpy.try_shutdown(context=self.context)

    def receive_image(self, message):
        frame = decode_image(message, "bgr8")
        if frame is not None:
            _, _, relative = self.publish_depth(frame, message.header.stamp)
            self.show_relative_depth(relative)

    def publish_depth(self, frame, stamp):
        result = self.model(frame, verbose=False)[0]
        depth = result.depth.data.cpu().numpy()
        relative = relative_depth_image(depth)
        height, width = frame.shape[:2]
        if relative.shape != (height, width):
            relative = cv2.resize(relative, (width, height), interpolation=cv2.INTER_NEAREST)
        self.depth_pub.publish(encode_image(relative, "mono8", stamp))
        return result, depth, relative

    def close(self):
        if self.timer is not None:
            self.timer.cancel()
        if self.cap is not None:
            self.cap.release()
        if self.cap is not None or self.image_sub is not None:
            cv2.destroyAllWindows()


def main(args=None):
    node = None
    try:
        rclpy.init(args=args)
        node = DepthDetectNode()
        node.start()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        if node is None:
            print(f"ROS 2 深度节点启动失败：{exc}")
        else:
            node.get_logger().error(str(exc))
        return 1
    finally:
        try:
            if node is not None:
                try:
                    node.close()
                finally:
                    node.destroy_node()
        finally:
            rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
