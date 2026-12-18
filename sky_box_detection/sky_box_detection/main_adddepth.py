"""USB 摄像头：用配对的相对深度图辅助 HSV 色块与边界检测。"""

# ROS 2 参数配置摄像头编号和最大角度；math 提供角度和向量长度计算。
# cv2 是 OpenCV；numpy 简写为 np，用数组表示图像并批量计算像素。
# 阅读顺序建议：先看最下面的 main()，再看 detect()，最后看 find_boundary()。
# 每帧流程：BGR 图像 → HSV 颜色掩膜 → 去噪 → 最大连通色块 → 外轮廓
#           → 霍夫候选线 → 角度过滤 → 附近轮廓点拟合 → 画线、显示角度和调试图。
# 图像本质是 NumPy 数组：彩色图通常为 (高, 宽, 3)，访问像素用 [y, x]。
# 本程序每帧独立处理，没有跨帧跟踪；两条边长短接近时，选中的边可能切换。

import json
import math
from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from sky_box_detection.image_messages import decode_image, encode_image


# OpenCV 的 H 范围为 0~179，S/V 范围为 0~255。
# 降低 S/V 下限，兼顾暗光和强光下偏淡的颜色；不限制亮度上限。
# 字典用名称查找参数：每种颜色对应一个列表，列表里的 (下限, 上限) 是元组。
# 红色有两段 H 范围，检测时取两段区域的并集。
HSV_HUE_RANGES = {
    "BLUE": [(95, 135)],
    "RED": [(0, 12), (168, 179)],  # 红色跨越色相范围的两端
}
MIN_SATURATION = 50        # 保留一定颜色浓度，排除灰白色；越低越容易误检
MIN_BRIGHTNESS = 80      # 接受较暗色块；接近纯黑时色相不可靠，仍需排除
MIN_AREA_RATIO = 0.15       # 最大连通色块至少占画面 8%
MIN_LINE_RATIO = 0.25       # 直线至少达到画面短边的 25%
MAX_LINE_GAP_RATIO = 0.12   # 允许连接的小缺口长度，按画面短边计算（原：0.08）
MAX_ABS_ANGLE = 45.0        # 相对水平线允许的最大夹角，正负方向均适用（0~90）
FIT_DISTANCE = 5.0         # 只用距离候选直线 3 像素以内的外轮廓点拟合（原：3）
DRAW_COLORS_RGB = {"BLUE": (0, 180, 255), "RED": (255, 80, 0)}
MAX_PENDING_FRAMES = 4
DEPTH_TIMEOUT = 0.25


@dataclass
class PendingFrame:
    frame: np.ndarray
    deadline: float
    depth: np.ndarray | None = None
    resolved: bool = False


# def 只是定义函数，此时不会执行函数体；直到后面调用函数才运行。
def line_angle(line):
    """左到右上升为正，下降为负；范围 [-90°, 90°)，竖直为 -90°。"""
    # 序列解包：把四个端点坐标依次赋给四个变量。图像坐标原点在左上角。
    x1, y1, x2, y2 = line
    # atan2(dy, dx) 求方向的弧度，能处理竖直线；degrees 转成度。
    # 图像 y 向下增大，所以对 dy 取负。% 是取余，把无方向直线按 180° 周期归一化。
    return (math.degrees(math.atan2(-(y2 - y1), x2 - x1)) + 90) % 180 - 90


# component 是单通道二值图：选中色块为 255，其余为 0。
# max_angle=... 表示未传参数时使用默认上限；return None 表示没找到合格边界。
def find_boundary(component, max_angle=MAX_ABS_ANGLE):
    """只处理已选大色块的外轮廓，不处理内部孔洞或其他物体。"""
    # 二值图 shape 为 (高度, 宽度)；彩色图还会多一个通道数维度。
    height, width = component.shape
    # findContours 沿白色区域追踪边界，返回轮廓列表和轮廓层级；_ 表示不用的返回值。
    # RETR_EXTERNAL 仅取最外层轮廓，忽略孔洞；CHAIN_APPROX_NONE 保留每个轮廓像素点。
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    # zeros_like 创建与 component 格式相同的全 0 数组
    edges = np.zeros_like(component)
    # 在黑图上画轮廓：-1 表示全部轮廓，255 为白色，1 为线宽 1 像素。
    # 得到的 edges 只有外轮廓是白色，后续找线不会使用色块内部的纹理。
    cv2.drawContours(edges, contours, -1, 255, 1)
    # 画面裁切边缘不是真实分界，排除靠近边框的 5 像素。
    # NumPy 切片 [行, 列]：: 表示全部，:5 表示前 5 行，-5: 表示最后 5 行。
    # 连续赋值把上下两条边同时清零；下一行同理清除左右边框。
    edges[:5, :] = edges[-5:, :] = 0
    edges[:, :5] = edges[:, -5:] = 0
    short_side = min(height, width)
    # 概率霍夫变换：让边缘像素对可能的直线方向和位置投票，输出若干线段。
    # edges 是输入；1 为距离分辨率 1 像素；pi/360 为方向分辨率 0.5°。
    # threshold 为最低票数，minLineLength 为最短线长，maxLineGap 为允许连接的断口。
    # max(固定值, 比例值) 防止小分辨率下参数太小；int 把比例结果转为整数。
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360,
        threshold=max(20, int(short_side * 0.08)),
        minLineLength=max(20, int(short_side * MIN_LINE_RATIO)),
        maxLineGap=max(5, int(short_side * MAX_LINE_GAP_RATIO)),
    )
    # 没有检测到线时 OpenCV 返回 None，而不是空数组；is None 用来判断这种情况。
    if lines is None:
        return None

    # 先排除超角度线段，再按长度拟合；异常线不参与最终边界选择。
    # lines 的形状通常为 (N, 1, 4)，lines[:, 0] 去掉中间一层，得到 N 组端点。
    # (line for ... if ...) 是生成器表达式：逐条取出并筛掉角度超限的线段。
    # sorted 返回排序后的列表；key=lambda p: ... 是匿名函数，指定按线长排序。
    # hypot(dx, dy) 等于 sqrt(dx²+dy²)；reverse=True 表示从长到短。
    candidates = sorted(
        (line for line in lines.reshape(-1, 4) if abs(line_angle(line)) <= max_angle),
        key=lambda p: math.hypot(p[2]-p[0], p[3]-p[1]), reverse=True,
    )
    # nonzero 返回所有非零像素的行号、列号，分别对应 y、x（注意顺序）。
    ys, xs = np.nonzero(edges)
    # column_stack 把 x、y 两列组合成 N×2 点坐标；astype 转为 float32 供拟合使用。
    points_all = np.column_stack((xs, ys)).astype(np.float32)
    # 优先尝试较长候选线；找到合格结果便 return，全部失败才返回 None。
    for seed in candidates:
        # [:2] 取起点， [2:] 取终点；终点减起点得到沿线方向。
        origin = seed[:2].astype(float)
        direction = (seed[2:] - seed[:2]).astype(float)
        # norm 求向量长度；/= 表示除完后赋回，得到长度为 1 的单位方向向量。
        direction /= np.linalg.norm(direction)
        # 此处只是引用同一数组，不复制；后面的布尔索引会生成筛选后的点数组。
        points = points_all
        # 把方向 (dx, dy) 旋转 90° 得到法向量 (-dy, dx)，用于计算到直线的距离。
        normal = np.array([-direction[1], direction[0]])
        # 沿整条外轮廓收集共线点，避免只画出霍夫检测到的局部长度。
        # NumPy 广播让每个点都减去 origin；@ 是点积，沿单位法向量的投影就是有符号距离。
        # abs 后与门限比较，得到一组 True/False，标出离候选线足够近的轮廓点。
        near = np.abs((points - origin) @ normal) <= FIT_DISTANCE
        # 布尔索引：仅保留 near 为 True 的行；不必用 Python 循环逐点判断。
        points = points[near]
        # 至少需要两个点才能确定直线；continue 跳过本次循环，尝试下一条候选线。
        if len(points) < 2:
            continue
        # fitLine 用多个轮廓点拟合一条无限直线，比直接使用局部霍夫线段更稳定。
        # DIST_L2 最小化点到线的距离平方和；0 是该距离模型的默认参数。
        # 后两个 0.01 是位置和方向的收敛精度（方向精度以弧度计）。
        # 返回单位方向 (vx, vy) 和线上一点 (x0, y0)；ravel 把列数组展开成一维便于解包。
        vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        direction = np.array([vx, vy])
        origin = np.array([x0, y0])
        # 将各点投影到拟合直线方向，得到沿线的位置；最小/最大位置就是可见线段两端。
        # 直线上任一点都可写作 origin + 距离 * direction，因此不必延长到整张图边框。
        projection = (points - origin) @ direction
        endpoints = np.array([origin + projection.min() * direction,
                              origin + projection.max() * direction])
        # endpoints 为 2×2 数组；[:, 0] 是两个端点的 x，[:, 1] 是 y。
        # clip 限制坐标在图像内，防止拟合误差导致越界。
        endpoints[:, 0] = endpoints[:, 0].clip(0, width - 1)
        endpoints[:, 1] = endpoints[:, 1].clip(0, height - 1)
        # rint 四舍五入，astype(int) 转整数像素，ravel 展平，tuple 转成四坐标元组。
        line = tuple(np.rint(endpoints).astype(int).ravel())
        # 拟合后再检查一次角度，防止拟合结果从门限以内偏到门限以外。
        if abs(line_angle(line)) <= max_angle:
            return line
    return None


def learn_mask(hsv, seed, color):
    """用最大近处色块学习 HSV，红色的色相以 0 为中心展开。"""
    if not seed.any():
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    if count <= 1:
        return None
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[largest, cv2.CC_STAT_AREA] < max(64, seed.size * 0.001):
        return None

    samples = hsv[labels == largest].astype(np.int16)
    hue_ranges = HSV_HUE_RANGES[color]
    h_min, h_max = hue_ranges[0]
    if color == "RED":
        samples[:, 0] = (samples[:, 0] + 90) % 180 - 90
        h_min, h_max = hue_ranges[1][0] - 180, hue_ranges[0][1]

    low, high = np.percentile(samples, (5, 95), axis=0)
    padding = np.array([5, 20, 20])
    lower = np.floor(low - padding).clip([h_min - 5, 0, 0], [h_max + 5, 255, 255])
    upper = np.ceil(high + padding).clip([h_min - 5, 0, 0], [h_max + 5, 255, 255])
    h_low, s_low, v_low = lower.astype(int).tolist()
    h_high, s_high, v_high = upper.astype(int).tolist()
    if h_low < 0 <= h_high:
        negative = cv2.inRange(hsv, (h_low + 180, s_low, v_low), (179, s_high, v_high))
        positive = cv2.inRange(hsv, (0, s_low, v_low), (h_high, s_high, v_high))
        return cv2.bitwise_or(negative, positive)
    return cv2.inRange(hsv, (h_low % 180, s_low, v_low), (h_high % 180, s_high, v_high))


def detect(frame, max_angle=MAX_ABS_ANGLE, depth=None, near_depth_ratio=0.15):
    """输入 OpenCV 的 BGR 帧；按 HSV 色相识别，允许较宽亮度范围。"""
    # Python 支持连续比较，相当于同时满足 >=0 和 <=90；not 将条件取反。
    if not 0 <= max_angle <= 90:
        raise ValueError("最大夹角必须在 0~90 度之间。")
    # 摄像头读到的彩色帧是 BGR 排列；cvtColor 转到 HSV 后再按颜色范围筛选。
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    near = far = None
    if depth is not None and depth.shape == frame.shape[:2]:
        cutoff = int(255 * near_depth_ratio)
        near = cv2.inRange(depth, 1, cutoff)
        far = depth > min(255, 2 * cutoff)
    # results 字典保存本帧每种颜色的结果，供主窗口和调试窗口共同使用。
    results = {}
    # items() 同时遍历字典的键和值，name 为颜色名，hue_ranges 为该颜色的 H 区间列表。HSV_HUE_RANGES在程序首部定义。
    for name, hue_ranges in HSV_HUE_RANGES.items():
        # frame.shape 为 (高, 宽, 3)，[:2] 只取高宽，创建单通道二值掩膜。
        # uint8 为 8 位无符号整数，能存 0~255；0 表示背景，255 表示命中的颜色。
        mask = np.zeros(frame.shape[:2], np.uint8)  # 初始化掩膜全 0
        # 每个区间的两个数解包给 h_min/h_max；红色循环两次，蓝色一次。
        for h_min, h_max in hue_ranges:
            # inRange 要求 H、S、V 三个通道都落在上下限内（含端点），命中为 255，否则为 0。
            part = cv2.inRange(hsv, (h_min, MIN_SATURATION, MIN_BRIGHTNESS),
                               (h_max, 255, 255))
            # 按位或合并各区间：任一掩膜像素为 255，结果就为 255，相当于区域并集。相当于把hsv格式的区域筛选结果转化为二值掩膜。
            mask = cv2.bitwise_or(mask, part)
        learned = None if near is None else learn_mask(hsv, cv2.bitwise_and(mask, near), name)
        if learned is not None:
            mask = learned
        # 一次开运算去除小噪点，一次闭运算填补小缺口。
        # 5×5 的全 1 数组是形态学操作的邻域。开运算先腐蚀再膨胀，去小白点；
        # 闭运算先膨胀再腐蚀，填小黑洞/缺口。也可能改变很细的边缘，尺寸不宜过大。
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        if learned is not None:
            mask[far] = 0

        # 只选像素面积最大的连通色块，其他同色物体全部忽略。
        # 连通域分析把相连的白色像素归为同一块；connectivity=8 允许对角像素相连。
        # count 包含编号 0 的背景；labels 为每个像素所属编号；stats 每行存一块的位置、宽高、面积。
        # 最后一项是各块中心坐标，此处不用所以接到 _。
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)  # mask已经从hsv格式的区域转化为二值格式。
        # 同时初始化两个变量：面积比例为 0，边界为空；后面没找到目标时仍返回这些默认值。
        ratio, line = 0.0, None
        component = np.zeros_like(mask)  # 未达到面积门限时，最终选中区域为空。zeros_like函数返回与mask格式相同的全0数组。
        # 只有背景时 count=1，count表示总共有多少个编号；大于 1 才有候选色块。
        if count > 1:
            # stats[1:, ...] 排除背景；argmax 返回面积最大值在切片中的 索引。
            # 加 1 恢复成 labels 中真正的色块编号，int 转为普通 Python 整数。
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            # CC_STAT_AREA 是该块的像素数量；mask.size 是画面总像素数，相除得到面积占比。
            ratio = stats[largest, cv2.CC_STAT_AREA] / mask.size
            if ratio >= MIN_AREA_RATIO:
                # labels == largest 生成布尔图；True/False 转为 1/0，再乘 255 得到选中区域掩膜。
                component = np.uint8(labels == largest) * 255
                line = find_boundary(component, max_angle)
        # 每种颜色保存一个子字典；条件表达式 A if 条件 else B 用来在无边界时返回 None。
        # mask 包含所有命中色块；component 只包含达到面积门限的最大色块。
        results[name] = {
            "area_ratio": ratio, "large_area": ratio >= MIN_AREA_RATIO,
            "line": line,
            "angle": line_angle(line) if line is not None else None,
            "mask": mask, "component": component,  # 供调试窗口显示
            "depth_assisted": learned is not None,
        }
    return results


def draw_results(frame, results):
    """检测使用 HSV；显示标签的 RGB 配色在调用 OpenCV 时转为 BGR。"""
    # enumerate 在遍历结果时附带从 0 开始的行号；用于把两种颜色的文字画在不同行。
    for row, (name, result) in enumerate(results.items()):
        # [::-1] 表示倒序切片，把配置的 (R,G,B) 变成 OpenCV 绘图需要的 (B,G,R)。
        color = DRAW_COLORS_RGB[name][::-1]
        area_text = "YES" if result["large_area"] else "NO"
        boundary_text = "NO"
        if result["line"] is not None:
            x1, y1, x2, y2 = result["line"]
            # line 在原图上画线：输入图、起点、终点、BGR 颜色、像素线宽。它会直接修改 frame。
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            # f 字符串把变量嵌入文字；:+.1f 表示带正负号且保留一位小数。
            boundary_text = f"YES  angle={result['angle']:+.1f} deg"
        # :.1% 把 0.08 格式化成 8.0%；括号内相邻的字符串会自动拼接。
        label = (f"{name} area={area_text} ({result['area_ratio']:.1%})"
                 f"  boundary={boundary_text}")
        # OpenCV 内置字体不支持中文，预览标签使用英文。
        # putText 参数依次是图、文字、左下角位置、字体、缩放、颜色、线宽、线型；LINE_AA 为抗锯齿。
        cv2.putText(frame, label, (10, 30 + row * 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    cv2.putText(frame, "Q / ESC: quit", (10, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_debug_view(frame, results):
    """左列显示颜色二值掩膜，右列显示实际用于找边界的色块。"""
    # 调试图按原图宽高比缩小，每格最大宽度 400；max(1, ...) 防止高度被取整为 0。
    height, width = frame.shape[:2]
    tile_width = min(width, 400)
    tile_height = max(1, round(height * tile_width / width))
    rows = []
    for name, result in results.items():
        # 把单通道掩膜变成三通道，才能与彩色的选中区域拼接在同一张图里。
        mask_view = cv2.cvtColor(result["mask"], cv2.COLOR_GRAY2BGR)
        # 未选中的区域变黑，保留选中色块的真实颜色，方便检查暗光效果。
        # 同一图与自己按位与，像素值保持不变；mask 限定仅保留选中色块，其余置黑。
        selected_view = cv2.bitwise_and(frame, frame, mask=result["component"])
        if result["line"] is not None:
            x1, y1, x2, y2 = result["line"]
            cv2.line(selected_view, (x1, y1), (x2, y2), (0, 255, 0), 2)
        tiles = []
        for view, title in [(mask_view, f"{name}: color mask"),
                            (selected_view, f"{name}: selected block")]:
            # resize 的目标尺寸为 (宽, 高)；最近邻插值不混合黑白像素，适合观察二值掩膜。
            view = cv2.resize(view, (tile_width, tile_height),
                              interpolation=cv2.INTER_NEAREST)
            # 顶部补 28 像素黑边给标题；后面三个 0 分别为下、左、右边距。
            view = cv2.copyMakeBorder(view, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(view, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(view)
        # append 把结果加入列表；hstack 左右拼接两格，vstack 再把红蓝两排上下拼接。
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


class SkyBoxDepthAssist(Node):
    """采集彩色图，等待同一帧的深度图，再运行颜色检测。"""

    def __init__(self):
        super().__init__("main_adddepth")
        self.cap = None
        self.timer = None
        self.pending = {}
        self.image_pub = self.create_publisher(Image, "/camera/image_raw", 1)
        self.depth_sub = self.create_subscription(Image, "/camera/depthinfo", self.receive_depth, 4)
        # 深度 10；默认 RELIABLE + VOLATILE，每条消息只表示一种颜色。
        self.colorarea_pub = self.create_publisher(String, "/camera/colorarea", 10)
        self.angledeg_pub = self.create_publisher(String, "/camera/angledeg", 10)
        self.certeryvel_pub = self.create_publisher(String, "/camera/certeryvel", 10)

    def start(self):
        # read_only 防止运行中修改参数后，实际设备/算法与参数显示不一致。
        camera = self.declare_parameter(
            "camera", 2,
            ParameterDescriptor(description="摄像头编号", read_only=True),
        ).value
        self.max_angle = self.declare_parameter(
            "max_angle", MAX_ABS_ANGLE,
            ParameterDescriptor(description="最大绝对角度，范围 0~90 度", read_only=True),
        ).value
        if not 0 <= self.max_angle <= 90:
            raise ValueError("max_angle 必须在 0~90 度之间。")
        ratio = self.declare_parameter(
            "near_depth_ratio", 0.15,
            ParameterDescriptor(description="用于学习 HSV 的近距离灰度比例（0.01~1.0）"),
        ).value
        if not 0.01 <= ratio <= 1.0:
            raise ValueError("near_depth_ratio 必须在 0.01~1.0 之间。")
        self.add_on_set_parameters_callback(self.validate_parameters)

        self.cap = cv2.VideoCapture(camera)
        # self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640) 
        # self.cap.set(cv2.CAP_PROP_FPS, 10.0)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"无法打开摄像头 {camera}，请检查 USB 连接、编号和设备占用。"
            )
        cv2.namedWindow("Color masks - debug", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Color boundary detection", cv2.WINDOW_NORMAL)
        self.timer = self.create_timer(1.0 / 30.0, self.process_frame)
        self.get_logger().info(
            f"摄像头 {camera} 已打开，最大角度 {self.max_angle} 度；按 Q / Esc 或 Ctrl+C 退出。"
        )

    def validate_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name == "near_depth_ratio" and (
                not isinstance(parameter.value, float) or not 0.01 <= parameter.value <= 1.0
            ):
                return SetParametersResult(successful=False, reason="near_depth_ratio 必须是 0.01~1.0 的浮点数。")
        return SetParametersResult(successful=True)

    def process_frame(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("摄像头读取失败，请检查 USB 连接。")
        captured = monotonic()
        stamp = self.get_clock().now().to_msg()
        self.flush_pending()
        if not rclpy.ok(context=self.context) or len(self.pending) >= MAX_PENDING_FRAMES:
            return
        key = (stamp.sec, stamp.nanosec)
        if key in self.pending:
            return
        self.pending[key] = PendingFrame(frame, captured + DEPTH_TIMEOUT)
        self.image_pub.publish(encode_image(frame, "bgr8", stamp))

    def receive_depth(self, message):
        stamp = message.header.stamp
        pending = self.pending.get((stamp.sec, stamp.nanosec))
        if pending is None or pending.resolved:
            return
        if monotonic() < pending.deadline:
            depth = decode_image(message, "mono8")
            if depth is not None and depth.shape == pending.frame.shape[:2]:
                pending.depth = depth
            pending.resolved = True
        self.flush_pending()

    def flush_pending(self):
        while self.pending and rclpy.ok(context=self.context):
            key = next(iter(self.pending))
            pending = self.pending[key]
            if not pending.resolved and monotonic() < pending.deadline:
                break
            del self.pending[key]
            self.detect_and_display(pending.frame, pending.depth)

    def detect_and_display(self, frame, depth):
        ratio = self.get_parameter("near_depth_ratio").value
        results = detect(frame, self.max_angle, depth, ratio)
        self.publish_results(results, frame.shape[0])
        # 调试图先生成，避免 draw_results 的标注混入原始画面。
        debug = draw_debug_view(frame, results)
        modes = "  ".join(
            f"{name}: {'Depth + HSV' if result['depth_assisted'] else 'Fixed HSV'}"
            for name, result in results.items()
        )
        cv2.putText(debug, modes, (8, debug.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Color masks - debug", debug)
        cv2.imshow("Color boundary detection", draw_results(frame, results))
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            self.get_logger().info("收到退出按键，停止检测。")
            rclpy.try_shutdown(context=self.context)
        # 不查询 WND_PROP_VISIBLE，避免 Linux 窗口后端的兼容性问题。

    def publish_results(self, results, height):
        """每帧按蓝、红顺序发布；无合格边界时用 JSON null 表示。"""
        for color in ("BLUE", "RED"):
            result = results[color]
            line = result["line"]
            angle = float(result["angle"]) if line is not None else None
            center_y = float((int(line[1]) + int(line[3])) / (2.0 * height)) if line is not None else None
            for publisher, field, value in (
                (self.colorarea_pub, "area_ratio", float(result["area_ratio"])),
                (self.angledeg_pub, "angle_deg", angle),
                (self.certeryvel_pub, "center_y_ratio", center_y),
            ):
                message = String()
                message.data = json.dumps(
                    {"color": color, field: value}, separators=(",", ":"), allow_nan=False
                )
                publisher.publish(message)

    def close_camera(self):
        if self.timer is not None:
            self.timer.cancel()
        try:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
        finally:
            cv2.destroyAllWindows()


def main(args=None):
    node = None
    exit_code = 0
    try:
        rclpy.init(args=args)
        node = SkyBoxDepthAssist()
        node.start()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        if node is not None:
            node.get_logger().error(str(exc))
        else:
            print(f"ROS 2 节点启动失败：{exc}")
        exit_code = 1
    finally:
        try:
            if node is not None:
                try:
                    node.close_camera()
                finally:
                    node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.try_shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
