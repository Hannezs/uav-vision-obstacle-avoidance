import cv2
import numpy as np
import time
import threading
import queue
import torch
from ultralytics import YOLO
from src.config import (YOLO_CONF_THRESHOLD, YOLO_INFERENCE_TIMEOUT, DEPTH_PROCESSING_SCALE,
                        APF_SECTOR_COUNT, APF_SECTOR_ANGLES, APF_WALL_COEFF,
                        APF_WALL_FRONT_MULTIPLIER, APF_OBJECT_ROI_SCALE,
                        APF_OBJECT_COEFF, APF_OBJECT_HEADON_MULTIPLIER, MAX_YAW_RATE)

class PerceptionModule:
    """
    负责封装 YOLO 推理和深度图像计算逻辑。
    引入人工势场法 (APF) 计算全局与语义障碍物的排斥合力。
    """
    def __init__(self, model_path, safe_distance):
        self.model_path = model_path
        self.safe_distance = safe_distance
        
        # 异步队列资源
        self.inference_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue(maxsize=1)
        self.current_detections = []
        self.last_detection_time = 0
        
        # 线程管理
        self.inference_thread = None
        self.running = False
        self.model = None

    def start(self):
        """加载模型并启动异步推理线程"""
        print(f"正在加载深度学习模型 {self.model_path} ...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(self.model_path).to(device)
        print(f"模型加载成功，运行在: {device}")
        
        self.running = True
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()
        print("[Perception] 异步推理线程已启动")

    def stop(self):
        """安全停止推理线程"""
        self.running = False
        if self.inference_thread and self.inference_thread.is_alive():
            self.inference_thread.join(timeout=1.0)
            print("[Perception] 推理线程已安全退出")

    def _inference_loop(self):
        """后台推理主循环"""
        while self.running:
            try:
                # 获取最新帧
                rgb = self.inference_queue.get(timeout=YOLO_INFERENCE_TIMEOUT)
            except queue.Empty:
                continue

            if self.model:
                try:
                    results = self.model(rgb, verbose=False, conf=YOLO_CONF_THRESHOLD)
                    boxes = results[0].boxes
                    
                    # 放入结果队列之前清理旧的数据
                    if not self.result_queue.empty():
                        try: self.result_queue.get_nowait()
                        except queue.Empty: pass
                    
                    self.result_queue.put(boxes)
                except Exception as e:
                    print(f"[Perception] Inference Error: {e}")

    def push_frame(self, rgb):
        """由主控制循环调用：提供最新一帧给 YOLO 处理"""
        if not self.inference_queue.full():
            self.inference_queue.put(rgb)

    def process_vision(self, rgb, depth):
        """
        核心视觉处理：获取推理结果，结合深度图进行 ROI 采样与全局障碍物分析
        """
        # --- 1. 获取检测框 ---
        try:
            self.current_detections = self.result_queue.get_nowait()
            self.last_detection_time = time.time()
        except queue.Empty:
            # “鬼影”抑制：如果超过 0.5 秒没有新的推理结果，则抛弃旧边框防止虚假避障
            if time.time() - self.last_detection_time > 0.5:
                self.current_detections = []
                
        annotated_frame = rgb.copy()
        h, w, _ = rgb.shape
        center_x = w // 2
        
        # 避障变量初始化
        closest_obj_dist = 999.0
        avoid_active = False
        target_cls_name = ""
        
        # ====== 1. APF 人工势场排斥力计算 ====== 
        # 为了平滑控制，将引力/斥力的合力映射为机头 Yaw Rate 的修正量 (deg/s)
        repulsive_yaw = 0.0
        
        # 1.1 全局深度底图排斥 (白墙、障碍网)
        # 降采样深度图以提高计算 FPS
        h, w = depth.shape
        w_small = max(1, int(w * DEPTH_PROCESSING_SCALE))
        h_small = max(1, int(h * DEPTH_PROCESSING_SCALE))
        
        # 使用 INTER_NEAREST 最快插值
        depth_small = cv2.resize(depth, (w_small, h_small), interpolation=cv2.INTER_NEAREST)
        
        # 将中间带(飞行高度)横向均分为 N 个扇区评估
        sectors = APF_SECTOR_COUNT
        sec_w = w_small // sectors
        mid_band = depth_small[h_small//3:2*h_small//3, :]
        sector_depths = [np.min(mid_band[:, i*sec_w:(i+1)*sec_w]) for i in range(sectors)]
        global_min_dist = min(sector_depths) if sector_depths else 999.0
        
        # 定义扇区相对视野中心的角度分布 (-侧为左, +侧为右)
        sector_angles = APF_SECTOR_ANGLES
        
        for i, dist_val in enumerate(sector_depths):
            if dist_val < self.safe_distance:
                avoid_active = True
                # 距离越近，排斥力成平方级上升 (势场函数特征)
                mag = (self.safe_distance - dist_val) ** 2 * APF_WALL_COEFF 
                
                if i < len(sector_angles):
                    ang = sector_angles[i]
                    if ang < 0: 
                        repulsive_yaw += mag  # 左侧受阻受斥，产生向右偏航增量(+)
                    elif ang > 0:
                        repulsive_yaw -= mag  # 右侧受阻受斥，产生向左偏航增量(-)
                    else:
                        # 正前方满墙，强制叠加一个右转规避力场
                        repulsive_yaw += mag * APF_WALL_FRONT_MULTIPLIER
                    
        # 1.2 YOLO 语义对象的额外高危排斥力
        for box in self.current_detections:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            obj_cx = (x1 + x2) // 2
            obj_cy = (y1 + y2) // 2
            
            # 动态 ROI 中心采样，减少边框边缘的背景干扰
            roi_w = max(5, int((x2 - x1) * APF_OBJECT_ROI_SCALE))
            roi_h = max(5, int((y2 - y1) * APF_OBJECT_ROI_SCALE))
            
            # 计算原始 RGB 坐标系下的采样中心区域
            s_x1, s_x2 = max(0, obj_cx - roi_w // 2), min(w, obj_cx + roi_w // 2)
            s_y1, s_y2 = max(0, obj_cy - roi_h // 2), min(h, obj_cy + roi_h // 2)
            
            # 映射到深度图小尺寸坐标系
            d_x1 = int(s_x1 * DEPTH_PROCESSING_SCALE)
            d_x2 = int(s_x2 * DEPTH_PROCESSING_SCALE)
            d_y1 = int(s_y1 * DEPTH_PROCESSING_SCALE)
            d_y2 = int(s_y2 * DEPTH_PROCESSING_SCALE)
            
            # 边界保护
            d_x1, d_x2 = max(0, d_x1), min(w_small, d_x2)
            d_y1, d_y2 = max(0, d_y1), min(h_small, d_y2)
            
            # 在降采样后的深度图上切片
            if d_x2 > d_x1 and d_y2 > d_y1:
                depth_roi = depth_small[d_y1:d_y2, d_x1:d_x2]
                obj_depth = np.percentile(depth_roi, 20) if depth_roi.size > 0 else 999.0
            else:
                obj_depth = 999.0
            
            # 画图标记 (在原尺寸 RGB 上绘制)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated_frame, f"{cls_name} {obj_depth:.1f}m", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            if obj_depth < self.safe_distance:
                avoid_active = True
                if obj_depth < closest_obj_dist:
                    closest_obj_dist = obj_depth
                    target_cls_name = cls_name
                    
                # 语义对象危险度更高，采用更激进的排斥力
                offset = (obj_cx - center_x) / (w / 2) # -1.0 到 1.0
                yolo_mag = (self.safe_distance - obj_depth) ** 2 * APF_OBJECT_COEFF
                
                if offset < -0.1:
                    repulsive_yaw += yolo_mag
                elif offset > 0.1:
                    repulsive_yaw -= yolo_mag
                else:
                    repulsive_yaw += yolo_mag * APF_OBJECT_HEADON_MULTIPLIER # 直面障碍时强化闪避
                    
        # 对输出偏航角速度总排斥力进行限幅限制，防止原地打摆子
        smooth_yaw_cmd = np.clip(repulsive_yaw, -MAX_YAW_RATE, MAX_YAW_RATE)

        # ====== 2. 垂直脱困通道判断 ======
        # 使用降采样后的深度图顶部区域判断
        min_dist_top = np.min(depth_small[0:h_small//3, :]) if depth_small.size > 0 else 999.0
        vz_suggest = 0.0
        vertical_hint = ""
        # 墙根处(下方被堵)但上方非常空旷，建议上拉
        if global_min_dist < self.safe_distance and min_dist_top > global_min_dist + 2.0:
            vz_suggest = -1.5 
            vertical_hint = " ^UP^"
                
        vision_data = {
            "avoid_active": avoid_active,
            "smooth_yaw_cmd": smooth_yaw_cmd, # APF计算所得合力角速度
            "closest_obj_dist": closest_obj_dist,
            "global_min_dist": global_min_dist,
            "vz_suggest": vz_suggest,
            "hint": vertical_hint,
            "target_cls": target_cls_name
        }
        
        return annotated_frame, vision_data
