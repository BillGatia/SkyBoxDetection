"""OpenCV 与 ROS 2 的 8 位彩色、灰度图消息转换。"""

import numpy as np
from sensor_msgs.msg import Image


def encode_image(image, encoding, stamp):
    height, width = image.shape[:2]
    channels = 3 if encoding == "bgr8" else 1
    message = Image(
        height=height, width=width, encoding=encoding, is_bigendian=0,
        step=width * channels, data=image.tobytes(),
    )
    message.header.stamp = stamp
    return message


def decode_image(message, encoding):
    """格式或缓冲区大小无效时返回 None；支持行尾填充。"""
    channels = 3 if encoding == "bgr8" else 1
    width, height = message.width, message.height
    row_bytes = width * channels
    if (message.encoding != encoding or width == 0 or height == 0
            or message.step < row_bytes or len(message.data) != height * message.step):
        return None
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(height, message.step)
    shape = (height, width, channels) if channels == 3 else (height, width)
    return rows[:, :row_bytes].reshape(shape)
