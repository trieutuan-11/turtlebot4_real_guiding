# TurtleBot 4 — Robot Dẫn Đường Thích Nghi Tốc Độ (Triển khai Thực tế)

Hệ thống triển khai thực tế trên **TurtleBot 4 Standard** (iRobot Create 3 + Raspberry Pi 4 + RPLiDAR A1 360° + Camera OAK-D gắn hướng ra sau) chạy **Ubuntu 22.04 / ROS 2 Humble**, cho phép robot nhận lệnh chọn điểm đến bằng cử chỉ bàn tay, nhận diện & bám đúng người đi theo sau bằng hợp nhất Camera Re-ID + LiDAR 360° + Kalman Filter, và tự động thích nghi tốc độ Nav2 theo hành vi người đi bộ.

---

## 1. Kiến trúc hệ thống (3 Khối + Giao diện Điều khiển PyQt5)

- **Giao diện Trung tâm Điều khiển (`./launch_gui.sh`):** Thay thế hoàn toàn 8 terminal rời — khởi chạy theo 2 bước (Định vị AMCL+RViz2 → Toàn bộ Nav2 + Khối 1–2–3), nhúng camera sau trực tiếp (click để khóa mục tiêu), đổi nóng 4 thuật toán (`MPC`, `FF-P`, `Fuzzy`, `SFM`), 9 nút chọn khu vực đích, giám sát Ping / Pin / LiDAR Hz, đồ thị cuộn 30 giây thời gian thực, ghi rosbag và bảo trì Raspberry Pi 1-click.
- **Khối 1 — Nhận diện Cử chỉ bàn tay (`scripts/rear_camera_vision.py`):**
  - MediaPipe Hands đếm `1..9 ngón` (giữ `1.5s`) để chọn khu vực trong `config/lab_zones.yaml` và tự khóa Re-ID đúng người vừa giơ tay.
  - Nắm tay `0 ngón` (giữ `0.8s`) để hủy hành trình / dừng robot (`cancel`).
- **Khối 2 — Hợp nhất Camera Re-ID + LiDAR 360° + Kalman Filter 2D (`scripts/camera_person_reid.py`, `scripts/fused_human_tracker.py`):**
  - **Camera Re-ID:** YOLOv8n + đặc trưng **CIE Lab (`a*b*`) & HSV Saturation** (chịu lóa đèn hành lang, tự điều chỉnh vùng cắt khi đứng sát, EMA cập nhật dần màu áo) phân biệt người đi theo với người lạ cắt ngang.
  - **LiDAR 360° + KF 2D:** Ghép cặp 2 cẳng chân (`TWO_LEG`), kẹp vận tốc/nhiễu Huber chống trôi, ưu tiên tiền cảnh `FG-OVERRIDE` thoát bẫy vật thể tĩnh, giữ bám qua góc cua 90° và khoảng trễ Wi-Fi yếu (`2–6s`).
  - **Chống bám nhầm khi bị chắn:** Khi người lạ đứng chắn trước người đi theo → dừng hẳn chờ xác nhận lại (`WAIT_RECONFIRM`) cho tới khi Camera Re-ID thấy lại đúng người đi theo.
- **Khối 3 — Bộ điều khiển Tốc độ Thích nghi Nav2 (`scripts/adaptive_speed_supervisor.py`, `scripts/adaptive_controllers.py`, `scripts/cmd_vel_mux.py`):**
  - 4 bộ điều khiển đổi nóng được: **`MPC`** *(khuyên dùng)*, **`FF-P`**, **`Fuzzy` (20 luật)**, **`SFM`**, điều tiết Nav2 qua `/speed_limit`.
  - **`CLOSE_PULL_AWAY`:** Khi người đi quá sát (`< 1.15 m`), robot tự tăng tốc kéo giãn về khoảng cách lý tưởng `d* = 1.50 m`.
  - **`ALIGN_CAMERA` + `cmd_vel_mux`:** Tự xoay tại chỗ hướng camera sau về phía người khi người đứng lệch (`> 22°`), ưu tiên tuyệt đối trên `/cmd_vel_align` không bị Nav2 `velocity_smoother` ghi đè.
  - **Còi cảnh báo (`/cmd_audio`):** Khi người ở xa (`>= 2.2 m`) hoặc khuất quá `3.0s` mà không tiến lại gần, đế Create 3 tự phát còi 2 âm (`880 Hz → 1175 Hz`).

---

## 2. Cấu trúc Repository

```text
turtlebot4_real_guiding/
├── README.md
├── requirements.txt                         # Thư viện Python cần thiết
├── launch_gui.sh                            # Mở giao diện điều khiển PyQt5 bằng 1 lệnh
├── .gitignore
├── config/
│   ├── lab_zones.yaml                       # Danh sách 9 khu vực đích trên bản đồ tầng
│   └── nav2_real.yaml                       # Cấu hình Nav2 chống giật Wi-Fi + ObstacleLayer 2D
├── launch/
│   ├── real_localization.launch.py          # Map Server + AMCL (bond_timeout=0.0)
│   └── real_nav2.launch.py                  # Composed Nav2 Container + cmd_vel_mux
├── maps/
│   ├── lab.pgm & lab.yaml                   # Bản đồ quét thô từ RPLiDAR A1
│   ├── lab_clean.pgm & lab_clean.yaml       # Bản đồ đã làm sạch dùng cho Nav2
│   └── lab_clean_zones_preview.png          # Ảnh trực quan 9 khu vực
├── rviz/
│   └── navigation.rviz                      # Cấu hình RViz2 điều hướng
├── results/
│   ├── eval_test_hri_v3_20261216_172445.png # Kết quả thực nghiệm thực tế (FF-P)
│   └── eval_test_hri_v5_mpc_20261217_154302.png # Kết quả thực nghiệm thực tế (MPC)
└── scripts/
    ├── guiding_dashboard.py                 # Giao diện PyQt5 Trung tâm Điều khiển
    ├── rear_camera_vision.py                # Khối 1 + 2A: Cử chỉ tay + CIE Lab/Sat Re-ID
    ├── camera_person_reid.py                # Mô-đun Re-ID độc lập & đặc trưng CIE Lab+Sat
    ├── gesture_zone_selector.py             # Mô-đun nhận diện cử chỉ tay độc lập
    ├── fused_human_tracker.py               # Khối 2B: Hợp nhất Camera + LiDAR 360° + KF 2D
    ├── adaptive_controllers.py              # 4 thuật toán: MPC, FF-P, Fuzzy, SFM
    ├── adaptive_speed_supervisor.py         # Khối 3: Nav2 /speed_limit + FSM + ALIGN + /cmd_audio
    ├── cmd_vel_mux.py                       # Phân quyền /cmd_vel_align > /cmd_vel_nav_out
    ├── zone_navigator.py                    # Điều hướng tới 9 khu vực (/goto_zone)
    ├── cam_jpeg_relay.py                    # Nén ảnh JPEG trên Pi giảm ~18x tải Wi-Fi
    └── record_guiding_bag.sh                # Script ghi rosbag chuẩn để phân tích
```

---

## 3. Cài đặt (Ubuntu 22.04 — ROS 2 Humble)

Không cần `colcon build` — chỉ cần cài các gói ROS 2 Humble và Python tiêu chuẩn:

```bash
sudo apt update
sudo apt install -y \
  python3-pip python3-pyqt5 \
  ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-slam-toolbox \
  ros-humble-rviz2 ros-humble-irobot-create-msgs

git clone <URL-REPO-CUA-BAN> turtlebot4_real_guiding
cd turtlebot4_real_guiding
pip3 install -r requirements.txt
```

*(Lưu ý: Trọng số `yolov8n.pt` được Ultralytics tự động tải về ở lần chạy đầu tiên; nếu mạng trường chặn multicast, tắt tường lửa PC bằng `sudo ufw disable` và kết nối qua FastDDS Discovery Server cổng `11811` của Pi.)*

---

## 4. Hướng dẫn Chạy trên Robot TurtleBot 4 thật

### Cách 1 (Khuyên dùng) — Giao diện Đồ họa 1-Click
```bash
# Đổi IP theo màn hình OLED trên robot (mặc định 10.11.97.121)
ROS_DISCOVERY_SERVER="10.11.97.121:11811" ./launch_gui.sh
```
1. Kiểm tra trên thanh trên cùng: **Wi-Fi (xanh)**, **Pin**, **LiDAR (`~7.8 Hz`)**.
2. Bấm **`▶ BƯỚC 1: Bật Định vị (AMCL) + RViz2`** → dùng **2D Pose Estimate** trên RViz2 căn tia đỏ `/scan` khớp tường đen.
3. Bấm **`▶ BƯỚC 2: Bật Dẫn đường (Nav2 + Khối 1-2-3)`** → giơ `1..9 ngón` trước camera sau (hoặc bấm trực tiếp 9 nút khu vực trên giao diện).
4. *(Tùy chọn khi Wi-Fi đông)* Copy `scripts/cam_jpeg_relay.py` sang Pi (`scp scripts/cam_jpeg_relay.py ubuntu@10.11.97.121:~/`), bấm **`Bật Nén JPEG (Pi)`** và tick **`Nén JPEG`**.

### Cách 2 — Chạy thủ công từng Terminal
Nạp biến môi trường chung ở đầu mỗi terminal (**`unset ROS_SUPER_CLIENT`** cho mọi node đang chạy; chỉ dùng `ROS_SUPER_CLIENT=True` khi chạy `ros2 topic list` hoặc `ros2 bag record`):
```bash
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=0 ROS_DISCOVERY_SERVER="10.11.97.121:11811"
unset ROS_SUPER_CLIENT
```
- **Terminal 1 (AMCL):** `ros2 launch launch/real_localization.launch.py`
- **Terminal 2 (RViz2):** `rviz2 -d rviz/navigation.rviz`
- **Terminal 3 (Nav2 + Mux):** `ros2 launch launch/real_nav2.launch.py`
- **Terminal 4 (Khu vực):** `python3 scripts/zone_navigator.py`
- **Terminal 5 (Camera Sau):** `python3 scripts/rear_camera_vision.py` *(thêm `--compressed` nếu chạy nén JPEG trên Pi)*
- **Terminal 6 (Tracker Hợp nhất):** `python3 scripts/fused_human_tracker.py`
- **Terminal 7 (Điều khiển Thích nghi):** `python3 scripts/adaptive_speed_supervisor.py --controller mpc`
- **Terminal 8 (Ghi Rosbag):** `./scripts/record_guiding_bag.sh test_mpc`

---

## 5. Kết quả Thực nghiệm trên Robot thật (`d* = 1.50 m`, `v_max = 0.30 m/s`)

- **Lượt chạy khứ hồi `20.1 m` (`FF-P`, `199.9s`):** tỷ lệ mất dấu **`0.0%`**, `mean d = 1.46 m`, **`MAE = 0.33 m`**, `RMSE = 0.47 m`, giữ trong `[1.0, 2.0] m` đạt **`79.1%`**, `ALIGN_CAMERA` xoay bắt lại `13/15` lần, còi `/cmd_audio` kích hoạt chuẩn `3.0s`.
- **Lượt chạy `26.3 m` (`MPC`, `256.2s`):** giảm **`1.9x` RMS gia tốc** (`0.304 → 0.157 m/s²`) và **`3.3x` RMS độ giật Jerk** (`3.699 → 1.108 m/s³`), **`0` lần rớt `IDLE_WAIT_LOCK`** qua 17 khoảng trễ Wi-Fi.

![Đánh giá thực nghiệm FF-P](results/eval_test_hri_v3_20261216_172445.png)

![Đánh giá thực nghiệm MPC](results/eval_test_hri_v5_mpc_20261217_154302.png)

---

## 6. Lệnh bảo trì nhanh TurtleBot 4 (SSH Raspberry Pi)

```bash
# Khởi động lại dịch vụ ROS 2 trên Pi
ssh -t ubuntu@10.11.97.121 "sudo systemctl restart turtlebot4.service"

# Khởi động lại toàn bộ Pi
ssh -t ubuntu@10.11.97.121 "sudo reboot"

# Tắt Pi để sạc pin Create 3 nhanh hơn
ssh -t ubuntu@10.11.97.121 "sudo shutdown -h now"
```
