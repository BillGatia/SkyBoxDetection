
import cv2

# 打开默认摄像头（0代表电脑默认摄像头）
cap = cv2.VideoCapture(2)

# 检查摄像头是否打开成功
if not cap.isOpened():
    print("摄像头打开失败！")
    exit()

print("摄像头已成功打开，按 Q 键退出。")

while True:
    # 读取摄像头画面
    ret, frame = cap.read()

    if not ret:
        print("无法获取摄像头画面")
        break

    # 显示画面
    cv2.imshow("Python 摄像头", frame)

    # 按 Q 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放摄像头
cap.release()

# 关闭所有窗口
cv2.destroyAllWindows()
