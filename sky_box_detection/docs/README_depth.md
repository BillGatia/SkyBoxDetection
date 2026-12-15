## 构建与加载
```bash
cd ~/SkyBoxDetection
source /opt/ros/humble/setup.bash
colcon build --packages-select sky_box_detection && source install/setup.bash
```

## 启动方式

### 深度辅助（两个终端）

终端 1 负责打开摄像头、发布彩色图和识别结果：

```bash
ros2 run sky_box_detection main_adddepth --ros-args \
  -p camera:=2 -p max_angle:=45.0 -p near_depth_ratio:=0.15
```

终端 2 从话题取图，发布灰度深度图并显示 `Relative depth map` 窗口：

```bash
ros2 run sky_box_detection depth_detect_node --ros-args \
  -p input_image_topic:=/camera/image_raw \
  -p weights:="$HOME/SkyBoxDetection/yolo26n-depth.pt"
```

### 固定 HSV（单终端）

停止辅助模式的两个节点后运行。适合现场要关闭 YOLO 或恢复固定阈值时使用。

```bash
ros2 run sky_box_detection sky_box_detection --ros-args \
  -p camera:=2 -p max_angle:=45.0
```

### 单独调试深度节点（单终端）

先释放同一摄像头。省略 `input_image_topic` 时，深度节点直接打开摄像头并显示原图、叠加图、两张着色图和灰度图。

```bash
ros2 run sky_box_detection depth_detect_node --ros-args \
  -p camera:=0 -p weights:="$HOME/SkyBoxDetection/yolo26n-depth.pt"
```

## 参数

| 节点 | 参数 | 默认值 | 用法 |
| --- | --- | --- | --- |
| 两个颜色节点 | `camera` | `2` | USB 摄像头编号 |
| 两个颜色节点 | `max_angle` | `45.0` | 边界相对水平线的最大绝对角度，传 `0.0`～`90.0` |
| `main_adddepth` | `near_depth_ratio` | `0.15` | 近区灰度比例，传 `0.01`～`1.0`，可在线修改 |
| `depth_detect_node` | `input_image_topic` | 空 | 辅助模式设为 `/camera/image_raw`，留空时从 USB 取图 |
| `depth_detect_node` | `camera` | `0` | 仅在直接从 USB 取图时生效 |
| `depth_detect_node` | `weights` | `yolo26n-depth.pt` | 现场建议传本地绝对路径 |

除 `near_depth_ratio` 外，其余参数在启动时设置。默认用灰度 `1～38` 学习 HSV，并对成功学习的颜色过滤灰度 `77～255` 的像素。深度匹配超时（250 ms）、无效或样本不足时，回退到固定 HSV。颜色调试窗口显示每种颜色当前使用 `Depth + HSV` 还是 `Fixed HSV`。

```bash
ros2 param get /main_adddepth near_depth_ratio
ros2 param set /main_adddepth near_depth_ratio 0.20
```

## 话题与数据格式

| 话题 | 类型 | 格式 |
| --- | --- | --- |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | `bgr8`，`H×W×3` 的 `uint8`，`step = width × 3` |
| `/camera/depthinfo` | `sensor_msgs/msg/Image` | `mono8`，`H×W` 的 `uint8`，`step = width` |
| `/camera/colorarea` | `std_msgs/msg/String` | `{"color":"BLUE","area_ratio":0.35}` |
| `/camera/angledeg` | `std_msgs/msg/String` | `{"color":"BLUE","angle_deg":12.5}` |
| `/camera/certeryvel` | `std_msgs/msg/String` | `{"color":"BLUE","center_y_ratio":0.6}` |

- 辅助模式下，彩色图和深度图的宽高及 `header.stamp` 相同，按时间戳配对。
- 深度按每帧归一化，最近为 `0`（黑），最远为 `255`（白），无效值也为 `0`。灰度表示帧内相对距离，不能直接换算成米。订阅回调中可用 `np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)` 读取本节点发布的 `mono8` 图像。

## 现场检查

```bash
ros2 pkg executables sky_box_detection
ros2 node list
ros2 topic info /camera/depthinfo -v
ros2 topic hz /camera/image_raw
ros2 topic hz /camera/depthinfo
```

- **没有深度窗口**：先确认 `/camera/image_raw` 有帧，再确认深度节点加载了权重，并从本机桌面终端启动。