"""USB 摄像头：HSV 大色块和外边界直线（排除倾斜过大的边界）。"""

import argparse
import math

import cv2
import numpy as np


# OpenCV 的 H 范围为 0~179，S/V 范围为 0~255。
# 降低 S/V 下限，兼顾暗光和强光下偏淡的颜色；不限制亮度上限。
HSV_HUE_RANGES = {
    "BLUE": [(95, 135)],
    "RED": [(0, 12), (168, 179)],  # 红色跨越色相范围的两端
}
MIN_SATURATION = 50        # 保留一定颜色浓度，排除灰白色；越低越容易误检
MIN_BRIGHTNESS = 25        # 接受较暗色块；接近纯黑时色相不可靠，仍需排除
MIN_AREA_RATIO = 0.08       # 最大连通色块至少占画面 8%
MIN_LINE_RATIO = 0.25       # 直线至少达到画面短边的 25%
MAX_LINE_GAP_RATIO = 0.08   # 允许连接的小缺口长度，按画面短边计算
MAX_ABS_ANGLE = 45.0        # 相对水平线允许的最大夹角，正负方向均适用（0~90）
FIT_DISTANCE = 3.0         # 只用距离候选直线 3 像素以内的外轮廓点拟合
DRAW_COLORS_RGB = {"BLUE": (0, 180, 255), "RED": (255, 80, 0)}


def line_angle(line):
    """左到右上升为正，下降为负；范围 [-90°, 90°)，竖直为 -90°。"""
    x1, y1, x2, y2 = line
    return (math.degrees(math.atan2(-(y2 - y1), x2 - x1)) + 90) % 180 - 90


def find_boundary(component, max_angle=MAX_ABS_ANGLE):
    """只处理已选大色块的外轮廓，不处理内部孔洞或其他物体。"""
    height, width = component.shape
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    edges = np.zeros_like(component) #?
    cv2.drawContours(edges, contours, -1, 255, 1) #?
    # 画面裁切边缘不是真实分界，排除靠近边框的 5 像素。
    edges[:5, :] = edges[-5:, :] = 0
    edges[:, :5] = edges[:, -5:] = 0
    short_side = min(height, width)
    lines = cv2.HoughLinesP( #?
        edges, 1, np.pi / 360,
        threshold=max(20, int(short_side * 0.08)),
        minLineLength=max(20, int(short_side * MIN_LINE_RATIO)),
        maxLineGap=max(5, int(short_side * MAX_LINE_GAP_RATIO)),
    )
    if lines is None:
        return None

    # 先排除超角度线段，再按长度拟合；异常线不参与最终边界选择。
    candidates = sorted( #?
        (line for line in lines[:, 0] if abs(line_angle(line)) <= max_angle),
        key=lambda p: math.hypot(p[2]-p[0], p[3]-p[1]), reverse=True,
    )
    ys, xs = np.nonzero(edges)
    points_all = np.column_stack((xs, ys)).astype(np.float32)
    for seed in candidates:
        origin = seed[:2].astype(float)
        direction = (seed[2:] - seed[:2]).astype(float)
        direction /= np.linalg.norm(direction)
        points = points_all
        normal = np.array([-direction[1], direction[0]])
        # 沿整条外轮廓收集共线点，避免只画出霍夫检测到的局部长度。
        near = np.abs((points - origin) @ normal) <= FIT_DISTANCE
        points = points[near]
        if len(points) < 2:
            continue
        vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        direction = np.array([vx, vy])
        origin = np.array([x0, y0])
        projection = (points - origin) @ direction
        endpoints = np.array([origin + projection.min() * direction,
                              origin + projection.max() * direction])
        endpoints[:, 0] = endpoints[:, 0].clip(0, width - 1)
        endpoints[:, 1] = endpoints[:, 1].clip(0, height - 1)
        line = tuple(np.rint(endpoints).astype(int).ravel())
        if abs(line_angle(line)) <= max_angle:
            return line
    return None


def detect(frame, max_angle=MAX_ABS_ANGLE):
    """输入 OpenCV 的 BGR 帧；按 HSV 色相识别，允许较宽亮度范围。"""
    if not 0 <= max_angle <= 90:
        raise ValueError("最大夹角必须在 0~90 度之间。")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    results = {}
    for name, hue_ranges in HSV_HUE_RANGES.items():
        mask = np.zeros(frame.shape[:2], np.uint8) #?
        for h_min, h_max in hue_ranges:
            part = cv2.inRange(hsv, (h_min, MIN_SATURATION, MIN_BRIGHTNESS),
                               (h_max, 255, 255))
            mask = cv2.bitwise_or(mask, part) #?
        # 一次开运算去除小噪点，一次闭运算填补小缺口。
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 只选像素面积最大的连通色块，其他同色物体全部忽略。
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8) #?
        ratio, line = 0.0, None #?
        component = np.zeros_like(mask)  # 未达到面积门限时，最终选中区域为空
        if count > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            ratio = stats[largest, cv2.CC_STAT_AREA] / mask.size
            if ratio >= MIN_AREA_RATIO:
                component = np.uint8(labels == largest) * 255
                line = find_boundary(component, max_angle)
        results[name] = {
            "area_ratio": ratio, "large_area": ratio >= MIN_AREA_RATIO,
            "line": line,
            "angle": line_angle(line) if line is not None else None,
            "mask": mask, "component": component,  # 供调试窗口显示
        }
    return results


def draw_results(frame, results):
    """检测使用 HSV；显示标签的 RGB 配色在调用 OpenCV 时转为 BGR。"""
    for row, (name, result) in enumerate(results.items()):
        color = DRAW_COLORS_RGB[name][::-1]
        area_text = "YES" if result["large_area"] else "NO"
        boundary_text = "NO"
        if result["line"] is not None:
            x1, y1, x2, y2 = result["line"]
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            boundary_text = f"YES  angle={result['angle']:+.1f} deg"
        label = (f"{name} area={area_text} ({result['area_ratio']:.1%})"
                 f"  boundary={boundary_text}")
        # OpenCV 内置字体不支持中文，预览标签使用英文。
        cv2.putText(frame, label, (10, 30 + row * 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    cv2.putText(frame, "Q / ESC: quit", (10, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_debug_view(frame, results):
    """左列显示颜色二值掩膜，右列显示实际用于找边界的色块。"""
    height, width = frame.shape[:2]
    tile_width = min(width, 400)
    tile_height = max(1, round(height * tile_width / width))
    rows = []
    for name, result in results.items():
        mask_view = cv2.cvtColor(result["mask"], cv2.COLOR_GRAY2BGR)
        # 未选中的区域变黑，保留选中色块的真实颜色，方便检查暗光效果。
        selected_view = cv2.bitwise_and(frame, frame, mask=result["component"])
        if result["line"] is not None:
            x1, y1, x2, y2 = result["line"]
            cv2.line(selected_view, (x1, y1), (x2, y2), (0, 255, 0), 2)
        tiles = []
        for view, title in [(mask_view, f"{name}: color mask"),
                            (selected_view, f"{name}: selected block")]:
            view = cv2.resize(view, (tile_width, tile_height),
                              interpolation=cv2.INTER_NEAREST)
            view = cv2.copyMakeBorder(view, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(view, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(view)
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


def main():
    parser = argparse.ArgumentParser(description="USB 摄像头 HSV 色块外边界检测")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--max-angle", type=float, default=MAX_ABS_ANGLE,
                        help="相对水平线允许的最大夹角（0~90 度），默认 45")
    args = parser.parse_args()
    if not 0 <= args.max_angle <= 90:
        parser.error("--max-angle 必须在 0~90 度之间")
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开摄像头，请检查 USB 连接、编号和摄像头占用情况。")
        cv2.namedWindow("Color masks - debug", cv2.WINDOW_NORMAL)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("摄像头读取失败，请检查 USB 连接。")
            results = detect(frame, args.max_angle)
            # 先生成调试画面，避免主窗口文字混入选中色块的图像。
            cv2.imshow("Color masks - debug", draw_debug_view(frame, results))
            cv2.imshow("Color boundary detection", draw_results(frame, results))
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty("Color boundary detection", cv2.WND_PROP_VISIBLE) < 1:
                break
            if cv2.getWindowProperty("Color masks - debug", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
