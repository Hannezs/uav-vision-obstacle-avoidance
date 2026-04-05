import airsim
import cv2
import numpy as np
import time
import threading
import queue
import torch
from ultralytics import YOLO
from enum import Enum

# --------------------------
# 参数配置
# --------------------------
MODEL_PATH = "yolov8n.pt"  
SAFE_DISTANCE = 5.0        
CRUISE_SPEED = 2.0         
AVOID_YAW_RATE = 40        
KP_YAW = 60.0             # 平滑控制比例系数

class DroneState(Enum):
    IDLE = 0
    TAKEOFF = 1
    CRUISE = 2
    RTH = 3
    FAILSAFE = 4
    LANDING = 5
    MANUAL = 6

class DroneAgent:
    def __init__(self):
        self.state = DroneState.IDLE
        self.client = None
        self.model = None
        self.home_pos = None

        # 异步推理变量
        self.inference_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue(maxsize=1)
        self.current_detections = []
        self.last_detection_time = 0
        self.inference_thread = None
        self.running = True
        
        # 导航状态变量
        self.rth_evasion_expire = 0.0
        self.rth_evasion_direction = 1
        
        # 安全保护变量
        self.connection_fail_count = 0
        self.stuck_timer = 0
        self.stuck_last_dist = 99999.0
        self.stuck_count = 0

        # 手动控制状态
        self.manual_cmd_expire = 0.0
        self.manual_vx = 0
        self.manual_vy = 0
        self.manual_vz = 0
        self.manual_yaw = 0
        
    def handle_manual_control(self, key):
        """处理手动键盘输入 (带消抖和状态保持)"""
        speed = 2.0
        
        # 255 表示没有按键
        if key == 255:
            # 超过按键保持期，将参数清零
            if time.time() > self.manual_cmd_expire:
                self.manual_vx = 0
                self.manual_vy = 0
                self.manual_vz = 0
                self.manual_yaw = 0
        else:
            # 有按键时，分析按键并赋予相应速度
            key_char = chr(key).lower() if key < 255 else ''
            
            # W/S (前后)
            if key_char == 'w': self.manual_vx = speed
            elif key_char == 's': self.manual_vx = -speed
            else: self.manual_vx = 0 
            
            # A/D (左右)
            if key_char == 'a': self.manual_vy = -speed
            elif key_char == 'd': self.manual_vy = speed
            else: self.manual_vy = 0 

            # I/K (上下, NED坐标系下为正, 向上为负)
            if key_char == 'i': self.manual_vz = -1.5
            elif key_char == 'k': self.manual_vz = 1.5 
            else: self.manual_vz = 0
            
            # J/L (偏航)
            if key_char == 'j': self.manual_yaw = -30
            elif key_char == 'l': self.manual_yaw = 30
            else: self.manual_yaw = 0
            
            # 有效按键触发后，延长保持期 0.2 秒
            if key_char in ['w','s','a','d','i','k','j','l']:
                self.manual_cmd_expire = time.time() + 0.2
        
        # 发送速度指令 (机体坐标系)
        self.client.moveByVelocityBodyFrameAsync(
            float(self.manual_vx), float(self.manual_vy), float(self.manual_vz), 0.1, 
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            airsim.YawMode(True, float(self.manual_yaw))
        )
        return f"MANUAL [vx:{self.manual_vx:.1f} vy:{self.manual_vy:.1f}]"

    def _inference_loop(self):
        print("推理线程启动...")
        while self.running:
            try:
                # 获取最新帧 (超时避免死锁)
                rgb = self.inference_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if self.model:
                try:
                    results = self.model(rgb, verbose=False, conf=0.5)
                    boxes = results[0].boxes
                    
                    # 放入结果队列 (如果有旧的先拿走，确保只存最新的)
                    if not self.result_queue.empty():
                        try: self.result_queue.get_nowait()
                        except queue.Empty: pass
                    
                    self.result_queue.put(boxes)
                except Exception as e:
                    print(f"Inference Error: {e}")

    def initialize(self):
        """初始化模型与连接"""
        print(f"正在加载深度学习模型 {MODEL_PATH} ...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(MODEL_PATH).to(device)
        print(f"模型加载成功，运行在: {device}")

        # 启动推理线程
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()
        print("异步推理线程已启动")

        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)
        
        # 记录起飞点
        start_state = self.client.getMultirotorState().kinematics_estimated.position
        self.home_pos = np.array([start_state.x_val, start_state.y_val])
        print(f"返航点已记录: x={self.home_pos[0]:.1f}, y={self.home_pos[1]:.1f}")
        
    def takeoff(self):
        print("起飞...")
        self.state = DroneState.TAKEOFF
        self.client.takeoffAsync().join()
        self.client.moveByVelocityZAsync(0, 0, -2, 2).join() # 飞到2米高
        self.state = DroneState.CRUISE
        self.stuck_timer = time.time()
        print("=== 开启 AI 语义避障巡航 ===")
        print("操作说明: 按 'r' 键切换 [自动返航/手动巡航]，按 'q' 键降落退出")

    def get_observation(self):
        """获取传感器数据 (带异常处理)"""
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest("0", airsim.ImageType.Scene, False, False),   # RGB
                airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True)      # Depth
            ])
            
            if not responses or len(responses) < 2:
                return None, None

            # 1. 解析 RGB
            resp_rgb = responses[0]
            if resp_rgb.width == 0 or resp_rgb.height == 0: return None, None
            img1d = np.frombuffer(resp_rgb.image_data_uint8, dtype=np.uint8)
            rgb = img1d.reshape(resp_rgb.height, resp_rgb.width, 3)

            # 2. 解析 Depth
            resp_depth = responses[1]
            depth = airsim.list_to_2d_float_array(resp_depth.image_data_float, resp_depth.width, resp_depth.height)
            depth[depth > 100] = 100 

            return rgb, depth
            
        except Exception as e:
            # 捕获 airsim 内部超时或RPC错误
            print(f"[Sensor Error] 获取图像失败: {e}")
            return None, None

    def process_vision(self, rgb, depth, annotated_frame, detections):
        """核心视觉处理：使用异步推理结果 + 深度分析"""
        h, w, _ = rgb.shape
        center_x = w // 2
        
        # 使用传入的检测结果
        # results = self.model(rgb, verbose=False, conf=0.5) 
        # detections = results[0].boxes
        
        closest_obj_dist = 999
        avoid_active = False
        smooth_yaw_cmd = 0.0
        target_cls_name = ""
        
        # 遍历物体
        for box in detections:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            obj_cx = (x1 + x2) // 2
            obj_cy = (y1 + y2) // 2
            
            # 动态 ROI 采样
            box_w = x2 - x1
            box_h = y2 - y1
            roi_w = max(5, int(box_w * 0.3))
            roi_h = max(5, int(box_h * 0.3))
            
            s_x1, s_x2 = max(0, obj_cx - roi_w // 2), min(w, obj_cx + roi_w // 2)
            s_y1, s_y2 = max(0, obj_cy - roi_h // 2), min(h, obj_cy + roi_h // 2)
            
            depth_roi = depth[s_y1:s_y2, s_x1:s_x2]
            obj_depth = np.percentile(depth_roi, 20) if depth_roi.size > 0 else 999.0
            
            # 绘图
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(annotated_frame, (s_x1, s_y1), (s_x2, s_y2), (0, 255, 0), 1)
            cv2.putText(annotated_frame, f"{cls_name} {obj_depth:.1f}m", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # Debug
            # print(f"DEBUG: {cls_name} depth={obj_depth:.2f}m SAFE={SAFE_DISTANCE}m")

            # 避障决策
            if obj_depth < SAFE_DISTANCE and obj_depth < closest_obj_dist:
                closest_obj_dist = obj_depth
                target_cls_name = cls_name
                
                offset = (obj_cx - center_x) / (w / 2)
                target_yaw_rate = -KP_YAW * offset
                
                if abs(offset) > 0.1:
                    smooth_yaw_cmd = target_yaw_rate
                    avoid_active = True
                else:
                    smooth_yaw_cmd = 30.0 # 正前方死区默认右转
                    avoid_active = True
        
        # 全局深度分析
        h_third = h // 3
        min_dist_top = np.min(depth[0:h_third, :])
        global_min_dist = np.min(depth[h_third:2*h_third, :]) # 中间层
        
        # 垂直避障建议
        vz_suggest = 0.0
        vertical_hint = ""
        if global_min_dist < SAFE_DISTANCE:
            if min_dist_top > global_min_dist + 2.0:
                vz_suggest = -1.5 
                vertical_hint = " ^UP^"
                
        return {
            "avoid_active": avoid_active,
            "smooth_yaw_cmd": smooth_yaw_cmd,
            "closest_obj_dist": closest_obj_dist,
            "global_min_dist": global_min_dist,
            "vz_suggest": vz_suggest,
            "hint": vertical_hint,
            "target_cls": target_cls_name
        }

    def check_failsafe(self, dist_to_home):
        """检查是否卡住"""
        current_time = time.time()
        if current_time - self.stuck_timer > 5.0:
            delta_dist = self.stuck_last_dist - dist_to_home
            
            if delta_dist < 0.5:
                self.stuck_count += 1
                print(f"[Warning] RTH 路径停滞! (尝试 {self.stuck_count}/3)")
            else:
                self.stuck_count = 0
                print(f"[Info] RTH 正常前进")
            
            self.stuck_last_dist = dist_to_home
            self.stuck_timer = current_time

            if self.stuck_count >= 3:
                print("!!! 触发悬停保护: 向上爬升脱困 !!!")
                self.state = DroneState.FAILSAFE
                return True
        return False

    def execute_failsafe(self):
        """执行脱困动作"""
        self.client.moveByVelocityAsync(0, 0, 0, 1.0).join() # 刹车
        curr_z = self.client.getMultirotorState().kinematics_estimated.position.z_val
        self.client.moveToZAsync(curr_z - 2.5, 1.0).join()   # 爬升
        
        # 重置状态
        self.stuck_count = 0
        self.stuck_timer = time.time()
        self.stuck_last_dist = 99999.0
        self.state = DroneState.RTH # 回到返航状态

    def land(self):
        """安全降落"""
        print("=== 正在平稳降落 ===")
        try:
            self.state = DroneState.LANDING
            self.client.moveByVelocityAsync(0, 0, 0, 2.0).join()
            
            state = self.client.getMultirotorState()
            current_z = state.kinematics_estimated.position.z_val
            if current_z < -1.5:
                self.client.moveToZAsync(-1.5, 0.5).join()
            
            self.client.landAsync().join()
            time.sleep(1)
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
            print("[OK] 已安全降落并上锁")
        except Exception as e:
            print(f"[Warning] 降落过程异常: {e}")

    def run(self):
        try:
            self.initialize()
            self.takeoff()
            
            while True:
                # 1. 输入处理
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'): break
                elif key == ord('r'):
                    if self.state in [DroneState.CRUISE, DroneState.MANUAL]:
                        self.state = DroneState.RTH
                        self.stuck_timer = time.time()
                        self.stuck_last_dist = 99999.0
                        print(">>> 切换模式: RTH <<<")
                    else:
                        self.state = DroneState.CRUISE
                        print(">>> 切换模式: CRUISE <<<")
                elif key == ord('m'):
                    if self.state != DroneState.MANUAL:
                        self.state = DroneState.MANUAL
                        print(">>> 切换模式: MANUAL (W/S/A/D/I/K/J/L) <<<")
                    else:
                        self.state = DroneState.CRUISE
                        print(">>> 切换模式: CRUISE (AI自动接管) <<<")

                # 2. 状态检查: 悬停保护
                if self.state == DroneState.FAILSAFE:
                    self.execute_failsafe()
                    continue

                # ------ 手动控制模式分支 ------
                if self.state == DroneState.MANUAL:
                    msg = self.handle_manual_control(key)
                    # 依然获取图像刷新显示
                    rgb, _ = self.get_observation()
                    if rgb is not None:
                        annotated = rgb.copy()
                        cv2.putText(annotated, f"Mode: {msg}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        cv2.putText(annotated, "W/S:Pitch A/D:Roll I/K:Up/Dn J/L:Yaw", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                        cv2.imshow("Drone Agent", annotated)
                    continue

                # 3. 感知 (带重连逻辑)
                rgb, depth = self.get_observation()
                if rgb is None:
                    self.connection_fail_count += 1
                    if self.connection_fail_count > 10: # 连续失败约1秒
                        print("[System] 连接不稳定，尝试重连...")
                        try:
                            self.client = airsim.MultirotorClient()
                            self.client.confirmConnection()
                            self.client.enableApiControl(True)
                            self.connection_fail_count = 0
                            print("[System] 重连成功!")
                        except Exception as e:
                            print(f"[System] 重连失败: {e}")
                    
                    if self.connection_fail_count > 50: # 5秒无法恢复
                        raise Exception("Lost Connection Permanently")
                    continue
                else:
                    self.connection_fail_count = 0
                
                # [异步推理] 发送帧到队列
                if not self.inference_queue.full():
                    self.inference_queue.put(rgb)
                
                # [异步推理] 尝试获取最新结果
                try:
                    self.current_detections = self.result_queue.get_nowait()
                    self.last_detection_time = time.time()
                except queue.Empty:
                    # 如果结果过期超过 0.5秒，清除旧检测，防止“鬼影”避障
                    if time.time() - self.last_detection_time > 0.5:
                        self.current_detections = []
                
                annotated_frame = rgb.copy()
                vision_data = self.process_vision(rgb, depth, annotated_frame, self.current_detections)
                
                # 4. 决策与控制
                vx, vy_world, yaw_mode_is_rate, yaw_val = 0, 0, True, 0
                z_val = -2.0
                obstacle_msg = "SAFE"
                
                # 公共变量解包
                avoid_active = vision_data["avoid_active"]
                global_min = vision_data["global_min_dist"]
                vz = vision_data["vz_suggest"]
                hint = vision_data["hint"]
                
                # ------ 状态机逻辑 ------
                if self.state == DroneState.RTH:
                    # 计算 RTH 向量
                    pos = self.client.getMultirotorState().kinematics_estimated.position
                    dx = self.home_pos[0] - pos.x_val
                    dy = self.home_pos[1] - pos.y_val
                    dist = np.sqrt(dx*dx + dy*dy)
                    
                    # HUD Arrow
                    h, w, _ = rgb.shape
                    target_yaw = np.arctan2(dy, dx)
                    q = self.client.getMultirotorState().kinematics_estimated.orientation
                    _, _, curr_yaw = airsim.to_eularian_angles(q)
                    diff_yaw = target_yaw - curr_yaw
                    while diff_yaw > np.pi: diff_yaw -= 2*np.pi
                    while diff_yaw < -np.pi: diff_yaw += 2*np.pi
                    
                    # Draw Arrow ...
                    cx, cy = w//2, h//2
                    hud_x = int(cx + 80 * np.sin(diff_yaw))
                    hud_y = int(cy - 80 * np.cos(diff_yaw))
                    cv2.arrowedLine(annotated_frame, (cx, cy), (hud_x, hud_y), (255, 255, 0), 3)
                    cv2.putText(annotated_frame, f"HOME {dist:.1f}m", (hud_x, hud_y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    if dist < 3.0:
                        print("!!! 已到达返航点 !!!")
                        break # 结束任务

                    # 检查是否卡住
                    if self.check_failsafe(dist): continue # 如果触发脱困，跳过本帧

                    # RTH 避障逻辑
                    obstacle_detected = avoid_active or (global_min < 3.0)
                    
                    if obstacle_detected:
                        self.rth_evasion_expire = time.time() + 1.5
                        # 确定避障方向
                        if avoid_active and vision_data["smooth_yaw_cmd"] < 0: self.rth_evasion_direction = -1
                        elif global_min < 3.0: self.rth_evasion_direction = 1 # 墙壁默认右绕
                    
                    if time.time() < self.rth_evasion_expire:
                        # [EVASION MODE]
                        yaw_mode_is_rate = True
                        yaw_val = 30 * self.rth_evasion_direction
                        vx = -0.5 if global_min < 1.5 else 1.0 # 离太近就倒车
                        obstacle_msg = f"RTH EVADING {hint}"
                    else:
                        # [HOMING MODE] 全局导航
                        yaw_mode_is_rate = False
                        yaw_val = np.degrees(target_yaw)
                        
                        safe_speed = CRUISE_SPEED * np.clip((min(vision_data["closest_obj_dist"], global_min) - 2.0)/4.0, 0.2, 1.0)
                        
                        if abs(np.degrees(diff_yaw)) < 45:
                            vx = (dx/dist) * safe_speed # Note: vx here is actually world_vx
                            vy_world = (dy/dist) * safe_speed
                        else:
                            vx, vy_world = 0, 0 # 原地旋转
                        
                        obstacle_msg = f"RTH >> HOME {dist:.1f}m"

                elif self.state == DroneState.CRUISE:
                    yaw_mode_is_rate = True
                    safe_speed = CRUISE_SPEED * np.clip((min(vision_data["closest_obj_dist"], global_min) - 2.0)/4.0, 0.2, 1.0)
                    
                    if not avoid_active:
                        if global_min < 2.0:
                            vx = -0.5
                            yaw_val = AVOID_YAW_RATE
                            obstacle_msg = f"BLOCKED {hint}"
                        else:
                            vx = safe_speed
                            yaw_val = 0
                    else:
                        vx = 0.5
                        yaw_val = vision_data["smooth_yaw_cmd"]
                    
                    obstacle_msg += hint

                # 5. 发送指令
                print(f"State: {self.state.name}, Msg: {obstacle_msg}, Vz: {vz}")
                
                if self.state == DroneState.RTH and (time.time() >= self.rth_evasion_expire):
                    # Global Frame Control
                    self.client.moveByVelocityZAsync(vx, vy_world, z_val, 3.0, 
                        airsim.DrivetrainType.MaxDegreeOfFreedom, 
                        airsim.YawMode(False, yaw_val))
                else:
                    # Body Frame Control
                    self.client.moveByVelocityBodyFrameAsync(float(vx), 0, float(vz), 3.0,
                        airsim.DrivetrainType.MaxDegreeOfFreedom,
                        airsim.YawMode(True, float(yaw_val)))

                # 6. 显示
                cv2.putText(annotated_frame, f"Mode: {self.state.name}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Drone Agent", annotated_frame)

        except Exception as e:
            print(f"ERROR: {e}")
        finally:
            self.running = False # 停止推理线程
            self.land()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    agent = DroneAgent()
    agent.run()
