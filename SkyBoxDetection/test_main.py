"""无需摄像头：python -m unittest -v。测试图像遵循 OpenCV 的 BGR 输入格式。"""

import math
import unittest

import cv2
import numpy as np

from main import detect, line_angle


class BoundaryTests(unittest.TestCase):
    def frame(self, angle=0, color=(255, 0, 0)):
        y, x = np.mgrid[:480, :640]
        theta = math.radians(angle)
        frame = np.full((480, 640, 3), 170, np.uint8)
        frame[(x - 320) * math.sin(theta) +
              (y - 240) * math.cos(theta) >= 0] = color
        return frame

    def test_signed_angles_and_long_extent(self):
        for name, color in [("BLUE", (255, 0, 0)), ("RED", (0, 0, 255))]:
            for angle in [-90, -60, -30, 0, 30, 60, 89]:
                with self.subTest(color=name, angle=angle):
                    result = detect(self.frame(angle, color), max_angle=90)[name]
                    self.assertTrue(result["large_area"])
                    self.assertIsNotNone(result["line"])
                    error = abs((line_angle(result["line"]) - angle + 90) % 180 - 90)
                    self.assertLess(error, 1)
                    x1, y1, x2, y2 = result["line"]
                    self.assertLess(min(x1, y1, 639-x1, 479-y1), 15)
                    self.assertLess(min(x2, y2, 639-x2, 479-y2), 15)

    def test_angle_filter_and_adjustable_limit(self):
        for angle in [-90, -60, -46, 46, 60, 89]:
            result = detect(self.frame(angle))["BLUE"]
            self.assertTrue(result["large_area"])
            self.assertIsNone(result["line"])
            self.assertIsNone(result["angle"])
        for angle in [-45, -30, 0, 30, 45]:
            result = detect(self.frame(angle))["BLUE"]
            self.assertIsNotNone(result["line"])
            self.assertAlmostEqual(result["angle"], angle, delta=1)
        self.assertIsNone(detect(self.frame(30), max_angle=20)["BLUE"]["line"])
        self.assertIsNotNone(detect(self.frame(60), max_angle=70)["BLUE"]["line"])
        for limit in [-1, 91, float("nan")]:
            with self.assertRaises(ValueError):
                detect(self.frame(), max_angle=limit)

    def test_valid_edge_selected_when_longest_edge_is_excluded(self):
        frame = np.full((480, 640, 3), 170, np.uint8)
        frame[40:440, 180:360] = (255, 0, 0)
        result = detect(frame)["BLUE"]
        self.assertIsNotNone(result["line"])
        self.assertAlmostEqual(line_angle(result["line"]), 0, delta=1)

    def test_merge_broken_boundary(self):
        frame = self.frame()
        for start in range(55, 600, 70):
            frame[230:255, start:start+15] = 170
        result = detect(frame)["BLUE"]
        x1, y1, x2, y2 = result["line"]
        self.assertGreater(math.hypot(x2-x1, y2-y1), 610)
        self.assertLess(abs(line_angle(result["line"])), 1)

    def test_ignore_other_objects_and_internal_hole(self):
        frame = np.full((480, 640, 3), 170, np.uint8)
        frame[160:440, 80:560] = (255, 0, 0)  # 最大色块
        frame[220:360, 120:530] = 170          # 内孔长边，不能参与拟合
        frame[20:80, 10:630] = (255, 0, 0)    # 较小同色块，边更长，仍应忽略
        result = detect(frame)["BLUE"]
        x1, y1, x2, y2 = result["line"]
        self.assertTrue(result["large_area"])
        self.assertLess(abs(line_angle(result["line"])), 1)
        self.assertTrue(abs(y1-160) <= 1 or abs(y1-439) <= 1)
        self.assertTrue(abs(y2-160) <= 1 or abs(y2-439) <= 1)
        self.assertGreaterEqual(min(x1, x2), 79)
        self.assertLessEqual(max(x1, x2), 560)

    def test_no_line_for_uniform_or_small_region(self):
        for color in [(170, 170, 170), (255, 0, 0), (0, 0, 255)]:
            for result in detect(np.full((480, 640, 3), color, np.uint8)).values():
                self.assertIsNone(result["line"])
        frame = np.full((480, 640, 3), 170, np.uint8)
        for x in range(30, 600, 100):
            frame[200:240, x:x+40] = (255, 0, 0)
        self.assertFalse(detect(frame)["BLUE"]["large_area"])

    def test_hsv_colors_and_channel_order(self):
        for name, color in [("BLUE", (210, 60, 40)), ("RED", (40, 60, 210))]:
            results = detect(self.frame(color=color))
            self.assertTrue(results[name]["large_area"])
            other = "RED" if name == "BLUE" else "BLUE"
            self.assertFalse(results[other]["large_area"])
        for color in [(140, 140, 140), (15, 0, 0), (130, 130, 150), (0, 200, 0)]:
            self.assertTrue(all(not r["large_area"] for r in
                                detect(self.frame(color=color)).values()))

    def test_dark_and_bright_colors(self):
        # 同时检查暗光、亮光、偏淡颜色以及红色色相两端。
        for name, hue in [("BLUE", 110), ("RED", 0), ("RED", 175)]:
            # 避开 S=50 的精确门限：HSV/BGR 的 8 位转换可能有约 1 的量化误差。
            for saturation in [60, 100, 255]:
                for brightness in [25, 40, 80, 160, 255]:
                    with self.subTest(name=name, s=saturation, v=brightness):
                        hsv = np.uint8([[[hue, saturation, brightness]]])
                        color = tuple(int(v) for v in cv2.cvtColor(
                            hsv, cv2.COLOR_HSV2BGR)[0, 0])
                        result = detect(self.frame(angle=30, color=color))[name]
                        self.assertTrue(result["large_area"])
                        self.assertIsNotNone(result["line"])
                        self.assertLess(abs(line_angle(result["line"]) - 30), 1)

    def test_shadow_and_highlight_on_same_block(self):
        for name, hue in [("BLUE", 110), ("RED", 0)]:
            hsv = np.zeros((480, 640, 3), np.uint8)
            hsv[:, :, 2] = 100  # 灰色背景
            hsv[200:440, 80:560, 0] = hue
            hsv[200:440, 80:560, 1] = 200
            hsv[200:440, 80:560, 2] = np.linspace(25, 255, 480).astype(np.uint8)
            hsv[200:440, 450:560, 1] = 60  # 高光处颜色变淡但仍保留色相
            result = detect(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))[name]
            x1, y1, x2, y2 = result["line"]
            self.assertGreater(math.hypot(x2-x1, y2-y1), 470)
            self.assertLess(abs(line_angle(result["line"])), 1)

    def test_disappearance_does_not_keep_old_line(self):
        self.assertIsNotNone(detect(self.frame())["BLUE"]["line"])
        blank = np.full((480, 640, 3), 170, np.uint8)
        self.assertIsNone(detect(blank)["BLUE"]["line"])
        full_blue = np.full((480, 640, 3), (255, 0, 0), np.uint8)
        self.assertIsNone(detect(full_blue)["BLUE"]["line"])


if __name__ == "__main__":
    unittest.main()
