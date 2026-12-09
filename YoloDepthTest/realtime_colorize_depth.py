import cv2
from ultralytics import YOLO
from ultralytics.utils.plotting import colorize_depth

# 加载深度模型
model = YOLO("yolo26n-depth.pt")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("无法打开摄像头，请检查摄像头连接或尝试将索引 0 改为 1。")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头画面。")
            break

        # 对当前帧进行深度估计
        result = model(frame, verbose=False)[0]
        depth = result.depth.data.cpu().numpy()  # H×W，单位：米

        # result.plot() 返回叠加在原图上的深度可视化
        overlay = result.plot()

        # 暖色着色
        depth_colored = colorize_depth(
            depth,
            cmap="spectral"
        )

        # 单独显示彩色深度图；固定 0–20 米的显示范围
        depth_metric = colorize_depth(
            depth,
            vmin=0.0,
            vmax=20.0,
            cmap="inferno",
            mode="metric",
        )

        cv2.imshow("Depth overlay", overlay)
        cv2.imshow("Depth map (warm colors)", depth_colored)
        cv2.imshow("Depth map (0-20 m)", depth_metric)
        cv2.imshow("Camera", frame)

        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()