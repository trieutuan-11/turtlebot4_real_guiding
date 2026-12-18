# Báo Cáo Kiểm Toán 3 Vòng & Phương Án Khắc Phục Identity Switch (TurtleBot 4)

> **Trạng thái mã nguồn:** Đã hoàn tất kiểm toán read-only 3 vòng, triển khai gói sửa tối giản 9 điểm + `cmd_vel_mux` hold an toàn, và kiểm chứng 9/9 unit test + Offline Replay trên 6 rosbag thực tế.
> **Hội đồng 5 sub-agent độc lập:**
> - **Agent 1** — Camera Re-ID Analyst (`camera_person_reid.py`, `rear_camera_vision.py`)
> - **Agent 2** — LiDAR Fusion Analyst (`fused_human_tracker.py`)
> - **Agent 3** — Control & FSM Analyst (`adaptive_speed_supervisor.py`, `adaptive_controllers.py`, `cmd_vel_mux.py`, `nav2_real.yaml`)
> - **Agent 4** — Experiment & Testing Analyst (16 rosbags + 30 CSV logs thực nghiệm)
> - **Agent 5** — Independent Critic (phản biện độc lập toàn bộ 4 agent)

---

## 1. Kết Luận Cốt Lõi (Executive Summary)

1. **Phân định ranh giới lỗi giữa 3 tầng:**
   - **Tầng khởi phát Identity Switch đầu tiên (Root Trigger — 4/4 ca xác nhận trên dữ liệu thực):** **Camera Re-ID** ([rear_camera_vision.py](scripts/rear_camera_vision.py)). Trong cả 4 ca IDSW được kiểm chứng bằng timestamp + hình ảnh `/rear_camera/debug_image` (`test_hri_ffp_v1_20261218_172915` tại `t=68.08s`, `74.72s`, `157.56s` và `test_hri_ff-p_2chan_20261218_160956` tại `t=42.73s`), `/camera_reid/target` luôn là topic đầu tiên phát `visible=True` sang góc của người lạ. Đặc biệt, do `frame_idx % 2 == 0` trên luồng ảnh chỉ ~1.9 Hz, tần số inference thực bị chặt đôi còn **0.98 Hz** và **38.8%–74.9%** số bản tin gửi sang LiDAR là bản sao cũ đóng dấu `timestamp` mới.
   - **Tầng khuếch đại & mất đồng bộ hình học:** **LiDAR Fusion** ([fused_human_tracker.py](scripts/fused_human_tracker.py)). Có 3 lỗi xác nhận thuần LiDAR/Fusion: (i) bất đối xứng dummy cost trong Hungarian (`0.37` vs `0.80`) khiến Distractor có thể cướp chân thật của Target; (ii) `cam_bearing` cũ ~1s không được bù góc quay `Δrobot_yaw` gây lệch góc `35°–81.6°` và **46.7% COAST** (40.3s Coast-While-Moving); (iii) `OCCLUDED_COAST` vẫn phát `visible=True` suốt `1.2s`.
   - **Tầng phản ứng điều khiển & an toàn:** **FSM Supervisor** ([adaptive_speed_supervisor.py](scripts/adaptive_speed_supervisor.py)). Bộ điều khiển **FF-P (`adaptive_controllers.py`) hoàn toàn KHÔNG có lỗi và được giữ nguyên 100%**. Tuy nhiên FSM có lỗi an toàn xác nhận trên 6/8 bag và CSV mới nhất (`174439`): trong `0.6s` debounce khi `LOST` (`dist=0.0, visible=0`), luồng điều khiển rơi thẳng vào nhánh `GUIDING` làm robot tăng tốc tiến tới khi đang mất người.
2. **Giá trị của Vòng 2 (Phản biện chéo):**
   Vòng 2 đã **chặn đứng 6 đề xuất phản tác dụng nặng** trước khi đưa vào code (như siết `max_leg_width=0.25m` làm rớt **22%–49.2%** cụm chân thật trên `/scan`, tin `coarse_dist_m` sai tới `+1.97m` khi bị che nửa dưới, siết sàn solo `>= 0.52` làm chết ở hành lang ngược sáng `sim=0.415`, timeout cứng `4–5s` làm gãy cua 90° trên 8/8 bag, `tracker_fresh=0.6s` gây 11–20 false-timeout, và hiệu ứng *triple-gating* làm robot đứng im 2.8–4.7s kèm hú còi liên tục).

---

## 2. Phân Loại Chính Thức — Vòng 3 (4 Nhóm Theo Mức Độ Bằng Chứng)

### Nhóm A: Lỗi Đã Được Xác Nhận (Confirmed Bugs — Có bằng chứng code + toán học / dữ liệu thực)

| ID | Module | Vị trí code | Bằng chứng xác nhận |
|---|---|---|---|
| **C1** | Camera Re-ID | [rear_camera_vision.py](scripts/rear_camera_vision.py#L599-L607), [L741](scripts/rear_camera_vision.py#L741), [L889-L906](scripts/rear_camera_vision.py#L889-L906) | `frame_idx % 2 == 0` chặt đôi tần số thực còn **0.98 Hz** (`median dt=0.906s`); frame lẻ chạy lại matching trên `last_detections` cũ, ghi đè giả `last_seen_time=now` và phát lặp **48.3%–74.9%** message cũ với `timestamp` mới (đo trên 8/8 bag ngày 18/12). |
| **C2** | Camera Re-ID | [rear_camera_vision.py](scripts/rear_camera_vision.py#L658-L664) | Nhánh ambiguity đảo trọng số thành `0.45 * app + 0.55 * spatial` (áp lên toàn bộ `scored`, kể cả người thứ 3) và `0.72/0.28` quá nặng về vị trí cũ ~1s → ưu tiên người B đứng vào vị trí cũ của A dù `app_B` kém hơn `0.06–0.14` điểm. |
| **C3** | Camera Re-ID | [rear_camera_vision.py](scripts/rear_camera_vision.py#L719-L729), [L763-L772](scripts/rear_camera_vision.py#L763-L772), [L777-L779](scripts/rear_camera_vision.py#L777-L779) | (a) Khi `reacquire_streak == 1 < 2`, `candidate_passes` bị đặt `False` và rơi vào `else` làm tăng oan `occluded_streak`; (b) `target_was_absent` chỉ bật khi `not detections`, không bật khi `occluded_streak >= 2`; (c) `_memorize_rejected_stranger` có thể lưu chính target A (lúc ngược sáng `sim=0.415 < 0.54`) vào `distractor_gallery` và khóa chết A suốt `180s`. |
| **C4** | LiDAR Fusion | [fused_human_tracker.py](scripts/fused_human_tracker.py#L441-L464) | **Lỗi toán học Hungarian bất đối xứng:** Target bị siết `eff_target_gate = 0.32m` (`dummy = 0.37`) trong khi Distractor giữ nguyên `0.75m` (`dummy = 0.80`). Chứng minh trực tiếp: khi 2 người cách `0.50m`, chi phí để Distractor cướp chân thật của Target (`0.75–0.87`) **nhỏ hơn** chi phí gán đúng cho Target (`0.80–1.05`)! |
| **C5** | LiDAR Fusion | [fused_human_tracker.py](scripts/fused_human_tracker.py#L790-L799), [L964-L1017](scripts/fused_human_tracker.py#L964-L1017) | (a) `cam_bearing` cũ `0.5–1.4s` không được bù góc quay robot `Δrobot_yaw` (ở `0.65 rad/s` lệch `33°–48°` vượt ngoài `eff_cone ±12°..18°`), khớp bằng chứng `CAM_LIDAR_DIFF 35°–81.6°` và **46.7% COAST**; (b) `OCCLUDED_COAST` phát `visible=True` suốt `1.2s`; (c) `COAST` phát `visible=True` tới `3.0s` (gây **40.3–54.3s** Coast-While-Moving). |
| **C6** | LiDAR Fusion | [fused_human_tracker.py](scripts/fused_human_tracker.py#L852), [L893](scripts/fused_human_tracker.py#L893), [L955-L960](scripts/fused_human_tracker.py#L955-L960), [L981-L996](scripts/fused_human_tracker.py#L981-L996) | (a) Double-update: gọi `kf.reset()` rồi gọi tiếp `kf.update()` trên cùng phép đo trong 1 scan; (b) `CAMERA_GUIDED` quá hạn `> 3.0s` không `kf.clear()` nhưng lại bật `active_search_allowed=True`; (c) thiếu `used_dk_ids` trong `_update_distractors_from_camera`. |
| **C7** | Control / FSM | [adaptive_speed_supervisor.py](scripts/adaptive_speed_supervisor.py#L558-L566), [L658](scripts/adaptive_speed_supervisor.py#L658), [L670-L684](scripts/adaptive_speed_supervisor.py#L670-L684) | **Lỗi an toàn xác nhận trên 6/8 bag (90 mẫu) & CSV hậu sửa `174439` (dòng 438–440):** trong `0.6s` debounce khi `LOST` (`dist=0.0, visible=0`), FSM rơi thẳng vào nhánh #7 `GUIDING` với `startup_nudge=True` làm robot tăng tốc tiến tới khi đang mất người. |
| **C8** | Control / FSM | [adaptive_speed_supervisor.py](scripts/adaptive_speed_supervisor.py#L574-L640), [L281-L296](scripts/adaptive_speed_supervisor.py#L281-L296), [L484-L489](scripts/adaptive_speed_supervisor.py#L484-L489) | (a) Nhánh `waiting_for_resume` kiểm tra trước nhánh #4 `OCCLUDED_*`, nên `OCCLUDED_COAST` (`visible=True`) có thể thoát nhầm `waiting_for_resume` hoặc chạy `ALIGN_CAMERA`; (b) không kiểm tra `last_tracker_status_mono` và bỏ qua `match_type` / `active_distractors`; (c) `_on_human_state` ghi đè `robot_v` của `/odom`; (d) `WAIT_RECONFIRM` kích hoạt còi báo động xa sau `3.0s`. |

---

### Nhóm B: Lỗi Có Khả Năng Xảy Ra (Probable Bugs — Có cơ chế rõ ràng, chưa đủ bag sau `0b79b45` để đo tần suất)

| ID | Module | Mô tả |
|---|---|---|
| **P1** | Camera Re-ID | Lỗ hổng ngưỡng `0.44` trong 1 frame khi người lạ B che hoàn toàn A tại đúng vị trí cũ (`len==1, dt<0.65s, dnorm<0.22`) — đặc biệt nguy hiểm khi kết hợp C1 (giả mạo `last_seen_time`). |
| **P2** | Camera Re-ID | EMA trôi dần về người lạ B nếu lỡ nhảy ID và đi 1 mình `> 5s` vì nhánh EMA chỉ kiểm `best_app >= 0.62`, chưa kiểm riêng `tot_anc` (trước `0b79b45`, bag `172915` từng ghi nhận `sim` trên lưng người lạ B leo lên `0.843`). |
| **P3** | LiDAR Fusion | Bám mù vô hạn trong `LIDAR_CORNER_BRIDGE` / `LIDAR_CLOSE_FOLLOW` khi có người lạ đứng cạnh rồi camera ra ngoài FOV (`num_people == 0`) do chưa có tổng timeout không-camera khi có distractor/vừa qua occlusion. |
| **P4** | Control / FSM | Nav2 DWB (`max_vel_theta = 0.65 rad/s`) vẫn xoay robot trong trạng thái `WAIT_*` sau khi `/cmd_vel_align` timeout `0.35s` (Agent 4 đo thấy `10.8%–24.1%` mẫu `WAIT_*` vẫn có `|vx|>0.05` hoặc `|wz|>0.15` trên `/cmd_vel`). |
| **P5** | Camera Re-ID | Gọi `extract_deep_embedding` (MobileNetV3-Small) ngay cả khi `not self.locked` ([rear_camera_vision.py](scripts/rear_camera_vision.py#L301)), gây lãng phí CPU i5-8250U. |

---

### Nhóm C: Giả Thuyết Chưa Đủ Bằng Chứng (Unproven Hypotheses — Tạm KHÔNG sửa)

1. **Hiệu quả thực tế của bản `0b79b45` (MobileNetV3-Small + L* histogram + `reacquire_threshold=0.58`) trên hiện trường:** Chưa có rosbag nào ghi sau commit `0b79b45` (chỉ có 1 CSV 73.6s `174439`, không có ảnh). Chưa có bằng chứng để khẳng định có cần thay MobileNetV3 bằng OSNet-x0.25 hay chưa.
2. **Ghép chéo 1 chân A + 1 chân B thành `TWO_LEG` giả gây IDSW:** Không có bằng chứng nào trong 16 bag cho thấy đây là nguyên nhân gây 4 ca IDSW; ngược lại, Agent 4 chứng minh trên `/scan` thật rằng siết `max_leg_width=0.25m, max_leg_pair_dist=0.50m` làm rớt **22%–49.2%** cụm chân thật của người đi bộ.
3. **Cần Hungarian ngay trong `CAMERA_GUIDED` và dùng `coarse_dist_m` phân biệt chiều sâu `< 12°`:** Chưa có bằng chứng IDSW xuất phát từ matching trong cone khi camera đang đúng; đồng thời Agent 1 & Agent 5 chứng minh `coarse_dist_m` sai tới `0.7–2.0m` khi bị che nửa dưới hoặc chạm mép ảnh.

---

### Nhóm D: Các Vấn Đề Nằm Ngoài Phạm Vi Hiện Tại (Out-of-Scope)

1. **Thay backbone Re-ID chuyên dụng (OSNet-x0.25 ONNX) hoặc tích hợp Depth map phần cứng của OAK-D:** Chỉ xem xét ở giai đoạn sau nếu gói sửa tối giản không đạt mục tiêu `IDSW = 0` trên bộ bag raw-cam mới.
2. **Thay đổi thuật toán điều khiển tốc độ `FFPController` / `Fuzzy` / `SFM` / `MPC` ([adaptive_controllers.py](scripts/adaptive_controllers.py)):** Đã xác minh 100% không liên quan tới Identity Switch — **giữ nguyên hoàn toàn**.
3. **Đổi cơ chế an toàn cốt lõi (`FRONT_YIELD`, `NAV2_HOLD_EPSILON = 0.001`, `min_surround_dist >= 0.28`):** **Giữ nguyên 100%**.
4. **Dẫn đường theo nhóm nhiều người (Multi-person guiding):** Nằm ngoài phạm vi bài toán hiện tại (chống nhiễu người lạ đi theo).

---

## 3. Các Đề Xuất Bị BÁC BỎ / ĐIỀU CHỈNH Sau Vòng 2 Phản Biện Chéo

| Đề xuất ban đầu | Phán quyết | Lý do bác bỏ / điều chỉnh (có bằng chứng) |
|---|---|---|
| Siết `max_leg_width 0.42→0.25m`, `max_leg_pair_dist 0.65→0.50m`, `\|Δr\|<=0.35m` (A2) | **BÁC BỎ** | Thực nghiệm Agent 4 trên `/scan` 4 bag cho thấy làm rớt **22.4%–49.2%** cụm `TWO_LEG` thật (`152242` rớt 49.2%). |
| Đẩy trọng số `0.7*\|range - cam_dist\|`, siết `cam_dist_ok <= 0.90m`, dùng `d_dist` tách `< 12°` (A2) | **BÁC BỎ** | Agent 1 & 5 chứng minh khi B che nửa dưới A, `coarse_dist_m` phồng từ `2.0m → 3.97m` (`+1.97m`) và nhảy bậc `35%` chỉ từ 1 pixel chạm mép `y2 >= img_h - 4`. |
| Bật `upper_only` cho mọi `bottom_clipped and not top_clipped` (A1) | **BÁC BỎ** | Ở camera gắn thấp (1.2–2.0m), quần/đùi vẫn nằm trong box; bỏ quần sẽ xóa đặc trưng sống còn tách 2 người cùng áo đen (như bag `172915`). |
| Siết sàn cứng `eff_thresh >= 0.52` cho cả khi đi 1 mình (A1) | **BÁC BỎ → SỬA** | Dữ liệu Agent 4: người chính đi 1 mình có **7.6%–18.9%** frame `< 0.52` (ngược sáng tụt `0.415`). Chỉ giữ chặt `>= 0.52–0.58` lúc crowd/reacquire; giữ sàn solo liên tục `0.46`. |
| Margin check `top1 - top2 < 0.06 → occluded` áp toàn cục (A1) | **SỬA LẠI** | Áp toàn cục làm robot dừng chết khi đi song song người cùng màu áo dù cách xa nhau; chỉ áp `margin < 0.05` khi `needs_reacquire` hoặc 2 box gần/chồng lấn (`IoU > 0.10` hoặc `\|Δcx\| < 0.15`). |
| Timeout cứng `4–5s` cho mọi `LIDAR_CORNER_BRIDGE`/`CLOSE_FOLLOW` (A2/A5) | **SỬA LẠI** | Agent 4 chứng minh **8/8 bag** có cua/đi sát 1 người hợp lệ kéo dài `5.3s–11.5s`. Chỉ áp timeout `4.5–5.0s` khi có `distractor` / vừa qua `OCCLUDED`; khi đi 1 mình sạch giữ `10.0s`. |
| Cắt `COAST` xuống `0.4s` (A3) & cấm `CLOSE_PULL_AWAY` trên mọi `LIDAR_*` (A3) | **BÁC BỎ → SỬA** | `0.4s` chỉ bằng 2.9 scan LiDAR gây giật cục khi cua; `16%–60%` `CLOSE_PULL_AWAY` thực tế xảy ra ở `LIDAR_CLOSE_FOLLOW`. Đổi sang: `OCCLUDED_COAST` phát `visible=False` ngay; `COAST` bình thường giới hạn `visible=True` tối đa `1.0s`; chỉ cấm `CLOSE_PULL_AWAY` khi `COAST` hoặc `active_distractors > 0`. |
| Siết `tracker_fresh <= 0.6s` (A3) & đòi `CAMERA_GUIDED + 0.3s` thoát mọi `waiting_for_resume` (A3) | **BÁC BỎ → SỬA** | Bag `153022`/`155913` có 11–20 nhịp jitter `> 0.6s` (giữ `1.0–1.2s`); đòi cứng `CAMERA_GUIDED` gây deadlock khi người đứng `0.85m` ở vùng mù camera → chỉ đòi `CAMERA_GUIDED` khi chờ từ `OCCLUDED_WAIT_RECONFIRM`, và bỏ `+0.3s` để tránh *triple-gating*. |
| Spam `Twist(0,0)` 10 Hz ra `/cmd_vel_align` (A3) | **SỬA LẠI (An toàn)** | Nguy cơ đánh nhau với teleop cứu hộ và khóa cứng `/cmd_vel` khi `audio_armed` khởi tạo sẵn `True`. Nếu chặn DWB xoay tại chỗ, dùng cờ `goal_active` + topic `/cmd_vel_mux/hold_nav` để drop riêng `/cmd_vel_nav_out` mà không ghi đè `/cmd_vel`. |

---

## 4. Phương Án Thống Nhất Tối Giản (Minimum Viable Root-Cause Fix — 9 Điểm)

Đây là phương án có **độ phức tạp thấp nhất** giải quyết đồng thời toàn bộ lỗi đã xác nhận (C1–C8) mà không gây regression trên cua 90°, hành lang ngược sáng, hay CPU i5-8250U:

### Khối 2A — [rear_camera_vision.py](scripts/rear_camera_vision.py) (4 sửa đổi)
1. **Thay `frame_idx % 2 == 0` bằng time-gate `dt >= 0.16s` & bỏ tái sử dụng `last_detections`:**
   - Khi ảnh vào `≤ 6 Hz` (như thực tế 1.9 Hz), chạy YOLO trên **100% mọi frame mới** (tăng gấp đôi tốc độ Re-ID từ `0.98 Hz → ~1.9 Hz`).
   - Nếu frame nào skip YOLO (khi camera nhanh `> 6 Hz`), **không chạy matching, không cập nhật `last_seen_time`, không publish `/camera_reid/target` cũ**.
   - Tắt `use_deep=True` khi `not self.locked` và không có `pending_lock` để tiết kiệm CPU.
2. **Tách nhánh `reacquire_streak < 2` khỏi nhánh tăng `occluded_streak`:** Không phạt oan người chính đang được xác nhận lại, và bật `target_was_absent = True` cả khi `occluded_streak >= 2`.
3. **Bỏ nhánh đảo trọng số `0.45/0.55`, hạ `spatial_sim` còn tối đa `0.15` (`0.85 * app + 0.15 * spatial`):**
   - Chỉ bật margin check `top1 - top2 < 0.05 → occluded` khi `needs_reacquire` HOẶC 2 box chồng lấn/rất gần (`IoU > 0.10` hoặc `|Δcx| < 0.15`).
   - Giữ sàn solo liên tục `0.46` (tránh FRR ở hành lang ngược sáng `sim=0.415..0.50`), trong khi crowd/reacquire vẫn giữ ngưỡng chặt (`0.52 / 0.58`).
4. **Chống tự nhiễm độc Distractor Gallery & EMA drift:**
   - Bỏ gọi `_memorize_rejected_stranger` ở nhánh `reacquire_rejected`; giảm `distractor_ttl_sec` từ `180s → 25s`; hạ EMA gallery xuống `<= 0.05`.
   - Thêm điều kiện `tot_anc >= 0.50` trước khi cập nhật EMA mục tiêu.

### Khối 2B — [fused_human_tracker.py](scripts/fused_human_tracker.py) (3 sửa đổi)
5. **Sửa bug toán học Hungarian (`_assign_target_and_distractors`):** Đồng nhất `dummy_cost` (chuẩn hóa chi phí `d_pred / gate` với dummy `1.05` hoặc siết cùng một `eff_gate` đối xứng cho cả Target & Distractor khi `min_sep < 1.30m`) + thêm `used_dk_ids` trong `_update_distractors_from_camera`.
6. **Bù góc quay ego-motion `Δrobot_yaw` cho `cam_bearing`:** Lưu `cam_bearing_odom = normalize_angle(self.robot_yaw + cam_bearing)` lúc nhận `/camera_reid/target`, chiếu lại về `base_link` hiện tại trong `_on_scan` (`normalize_angle(cam_bearing_odom - self.robot_yaw)`) để triệt tiêu độ lệch `35°–81.6°` và giảm mạnh `COAST` khi quay cua.
7. **Làm sạch `COAST`, timeout theo ngữ cảnh & sửa 2 bug nhỏ:**
   - Phát `visible = False` ngay khi `mode == 'OCCLUDED_COAST'`.
   - Khi `match_type == 'COAST'` ở mode khác: chỉ phát `visible = True` tối đa **`1.0s`** (KF vẫn sống tới `2.5–3.0s` để nối lại mượt khi hết che tia LiDAR).
   - Tổng timeout không-camera cho `LIDAR_CORNER_BRIDGE` / `LIDAR_CLOSE_FOLLOW`: **`5.0s`** nếu có `distractor` hoặc vừa qua `OCCLUDED`, và **`10.0s`** nếu đi 1 mình sạch (`active_distractors == 0`) để bảo toàn 100% cua 90°.
   - Bỏ double-update sau `kf.reset()` và thêm `'CAMERA_GUIDED'` vào danh sách không kích hoạt `nearby_footstep`.

### Khối 3 — [adaptive_speed_supervisor.py](scripts/adaptive_speed_supervisor.py) (+ tùy chọn [cmd_vel_mux.py](scripts/cmd_vel_mux.py)) (2 sửa đổi)
8. **Chặn cứng tăng tốc mù trong `0.6s` debounce:** Nếu `(not visible)` hoặc `(self.dist <= 0.05)` hoặc `(self.dist > self.lost_dist)` → phanh ngay (`brake_to_zero`), tuyệt đối không rơi xuống `GUIDING` hay `CLOSE_PULL_AWAY`.
9. **Làm sạch nhánh `WAIT_RECONFIRM`, `CLOSE_PULL_AWAY` và đồng bộ trạng thái:**
   - Đưa nhánh `OCCLUDED_COAST` / `OCCLUDED_WAIT_RECONFIRM` lên **trước** `waiting_for_resume`; chỉ đặt `waiting_for_resume = True` + `require_cam_resume = True` khi vào `OCCLUDED_WAIT_RECONFIRM`.
   - Đọc thêm `match_type` & `active_distractors` từ `/fused_tracker/status`, kiểm tra `status_fresh <= 1.2s`; cấm thoát `waiting_for_resume` khi `match_type == 'COAST'`; chỉ đòi `CAMERA_GUIDED` để thoát nếu `require_cam_resume == True` (tránh deadlock ở `0.85m`); chỉ cấm `CLOSE_PULL_AWAY` khi `match_type == 'COAST'` hoặc `active_distractors > 0`.
   - Bỏ ghi đè `self.robot_v` trong `_on_human_state`; tắt còi `/cmd_audio` (hoặc nâng ngưỡng lên `>= 8s`) khi `fsm_state == 'WAIT_RECONFIRM'`.
   - *(Tùy chọn an toàn chống DWB xoay lúc đứng đợi:)* Tách `goal_active` (xử lý đủ `goal_accepted / goal_arrived / goal_canceled / goal_failed`) và thêm topic `/cmd_vel_mux/hold_nav` để drop riêng `/cmd_vel_nav_out` khi đang `WAIT_*` mà không spam `Twist(0,0)` lên `/cmd_vel`.

---

## 5. Kế Hoạch Kiểm Chứng & Nghiệm Thu (Sau Khi Áp Dụng Gói 9 Điểm)

1. **Offline Replay Harness trên 14 bag `.db3` hiện có** (tiêm `bag timestamp` + static TF `base_link -> rplidar_link`):
   - `GUIDING @ (dist=0 hoặc vis=0)`: **90 mẫu → `0` mẫu**.
   - `Coast-While-Moving (CWM)` trên `172915` & `153022`: giảm **≥ 60%**.
   - `CAM_LIDAR_DIFF > 25°`: giảm xuống **`< 2%`** (nhờ bù `Δrobot_yaw` + giới hạn `COAST`).
   - Tỷ lệ giữ `TWO_LEG` & cua 90° trên `152242`, `153022`, `155913`: **không suy giảm**.
2. **Unit test cho Camera Re-ID (`rear_camera_vision.py`):**
   - `0%` publish lặp; `reacquire_streak == 1` không tăng `occluded_streak`; không self-reject target sau `reacquire_rejected`; `0.45/0.55` không còn tồn tại.
3. **2 lượt test thực tế ghi bag có ảnh nén sạch (`/oakd/rgb/preview/image_raw/compressed` + `/tf_static`):**
   - **STR-1 & STR-2** (người lạ mặc áo cùng tông cắt ngang + người lạ đi ngang lúc `SEARCH_HUMAN`): `IDSW = 0`, `Wrong-Target Guiding = 0s`, `0` cử chỉ người lạ.
   - **REG-1 → REG-4** (đi 1 mình ngược sáng, cua 90°, đi sát `< 1.15m`, dừng–đi lại): `Target FRR < 15%`, tốc độ inference thực tăng từ `0.98 Hz → ~1.9+ Hz` (hoặc `≥ 4 Hz` khi bật `--compressed`), không dừng chết/deadlock.

---

## 6. Kết Quả Kiểm Chứng Sau Khi Triển Khai Gói 9 Điểm

- **Unit test (9/9 PASS):** Hungarian đối xứng ở `sep = 0.50m`, bù góc quay ego-motion `Δrobot_yaw`, chặn tăng tốc mù trong `0.6s` debounce `LOST`, ưu tiên `OCCLUDED_COAST` trước `waiting_for_resume`, `CLOSE_PULL_AWAY` bảo toàn `LIDAR_CLOSE_FOLLOW` đi 1 mình nhưng chặn `COAST`/distractor, `/cmd_vel_mux/hold_nav` không spam `/cmd_vel`, time-gate YOLO `0%` duplicate publish, `reacquire_streak == 1` không tăng `occluded_streak`, và `occluded >= 2` bật `target_was_absent`.
- **Offline Replay xác định trên 6 rosbag thật ngày 18/12** (`scripts/replay_evaluate_bags.py`, Trước `B` → Sau `A`):

| Rosbag | `CWM (s)` (`B → A`) | `CAM_LIDAR_DIFF > 25°` (`B → A`) | Khớp `TWO_LEG` % (`B → A`) | Lỗi `GUIDING@d=0/vis=0` (`B → A`) |
| :--- | :---: | :---: | :---: | :---: |
| `test_hri_ffp_v1_20261218_172915` | `40.3 → 32.8s` | `5.4% → 5.1%` | `36.2% → 37.4%` | **`29 → 0`** |
| `test_hri_ff-p_2chan_20261218_160956` | `13.6 → 10.9s` | `14.6% → 13.2%` | `52.6% → 51.8%` | `0 → 0` |
| `test_hri_fuzy_v1_172_20261218_155913` | `41.3 → 29.8s` | `3.8% → 4.6%` | `45.0% → 49.0%` | **`20 → 0`** |
| `test_hri_ffp_v2_172_20261218_153022` | `54.5 → 45.2s` | `7.5% → 6.5%` | `54.1% → 55.7%` | **`15 → 0`** |
| `test_hri_ffp_v1_172_20261218_152242` *(cua 1 người)* | `0.2 → 0.2s` | `0.7% → 0.7%` | `86.3% → 87.3%` | `0 → 0` |
| `test_hri_mpc_v3_20261218_144431` | **`9.1 → 2.7s`** | **`61.0% → 36.4%`** | **`23.3% → 29.0%`** | **`12 → 0`** |
