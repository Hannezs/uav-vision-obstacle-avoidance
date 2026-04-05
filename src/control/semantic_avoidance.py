import sys
import os
import time
import cv2
import numpy as np
import airsim

# 动态将项目根目录加载到环境变量以使绝对导入生效
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.config import (MODEL_PATH, SAFE_DISTANCE, CRUISE_SPEED, AVOID_YAW_RATE, 
                        MAX_CONNECTION_FAILS, PID_KP, PID_KI, PID_KD, PID_MAX_OUT,
                        MANUAL_SPEED_XY, MANUAL_SPEED_Z_UP, MANUAL_SPEED_Z_DOWN, 
                        MANUAL_YAW_RATE, MANUAL_CMD_DURATION)
from src.control.states import DroneState
from src.simulation.flight_controller import FlightController
from src.vision.perception import PerceptionModule
from src.control.pid_controller import PIDController
from src.control.input_handler import InputHandler

class DroneAgent:
    """
    顶层系<Question ID="1" Shortcut="Q1" Order="" ElementType="question" QuestionType="closed" MinResponse="1" MaxResponse="1" Anonymity="1" AllowDK="1" Translated="0" >
<LongCaption></LongCaption>
<Modalities>undefined<Routings>
</Routings>
</Question>
统管线：
    整合飞行控制器、视觉感知模块、输入监听、以及核心任务状态机。
    """
    def __init__(self):
        self.state = DroneState.IDLE
        self.fc = FlightController()
        self.perception = PerceptionModule(MODEL_PATH, SAFE_DISTANCE)
        # RTH目标朝向 PID 追踪器，限制最大偏航角速度避免剧烈抖动
        self.rth_yaw_pid = PIDController(kp=PID_KP, ki=PID_KI, kd=PID_KD, max_out=PID_MAX_OUT)
        
        # 输入处理器
        self.input_handler = InputHandler()
        
        self.home_pos = None

        # 导航状态变量 (RTH墙体寻路与防抖)
        self.rth_evasion_expire = 0.0
        self.rth_evasion_direction = 1
        
        # 安全保护卡死检测变量
        self.stuck_timer = 0
        self.stuck_last_dist = 99999.0
        self.stuck_count = 0
        
    def initialize(self):
        """系统全家桶初始化"""
        # 1. 启动 YOLO 线程
        self.perception.start()
        # 2. 建立仿真连接
        self.fc.connect()
        
        # 3. 记录起飞点 (Home coordinate)
        start_state = self.fc.get_position()
        self.home_pos = np.array([start_state.x_val, start_state.y_val])
        print(f"[Agent] 返航点已记录: x={self.home_pos[0]:.1f}, y={self.home_pos[1]:.1f}")
        
    def takeoff(self):
        self.state = DroneState.TAKEOFF
        self.fc.takeoff(altitude=-2.0) # 飞至 2 米高度
        
        self.state = DroneState.CRUISE
        self.stuck_timer = time.time()
        print("\n=== 开启 AI 语义避障系统 ===")
        print(">> 操作说明:")
        print("   [r] 键 : 切换 返航模式 / 自动巡航")
        print("   [m] 键 : 切换 手动控制模式")
        print("   [q] 键 : 安全降落并退出程序\n")



    def check_failsafe(self, dist_to_home):
        """异常检测：停在某处过长时间"""
        curr_time = time.time()
        # 每 5 秒结算一次进度
        if curr_time - self.stuck_timer > 5.0:
            if self.stuck_last_dist - dist_to_home < 0.5:
                self.stuck_count += 1
                print(f"[Warning] 返航可能陷入死角！停滞警告 ({self.stuck_count}/3)")
            else:
                self.stuck_count = 0
                
            self.stuck_last_dist = dist_to_home
            self.stuck_timer = curr_time

            # 连续15秒未能缩短距离
            if self.stuck_count >= 3:
                self.state = DroneState.FAILSAFE
                return True
        return False

    def execute_failsafe(self):
        """执行爬升脱困程序"""
        print("!!! 触发悬停保护: 向上紧急爬升动作 !!!")
        self.fc.escape_stuck(climb_height=2.5)
        
        # 防卡死标志重置，继续执行之前的任务
        self.stuck_count = 0
        self.stuck_timer = time.time()
        self.stuck_last_dist = 99999.0
        self.state = DroneState.RTH 

    def run(self):
        """核心线程逻辑与状态机事件回环"""
        try:
            self.initialize()
            self.takeoff()
            
            while True:
                # -----------------
                #  1. 玩家输入监听
                # -----------------
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'): 
                    break
                elif key == ord('r'):
                    if self.state in [DroneState.CRUISE, DroneState.MANUAL]:
                        self.state = DroneState.RTH
                        # 每次切入 RTH 都重置卡死计时器
                        self.stuck_timer = time.time()
                        self.stuck_last_dist = 99999.0
                        print(">>> 系统切换: RTH (自动返航) <<<")
                    else:
                        self.state = DroneState.CRUISE
                        print(">>> 系统切换: CRUISE (巡航模式) <<<")
                elif key == ord('m'):
                    if self.state != DroneState.MANUAL:
                        self.state = DroneState.MANUAL
                        print(">>> 系统切换: MANUAL (键盘接管) <<<")
                    else:
                        self.state = DroneState.CRUISE
                        print(">>> 系统切换: CRUISE (AI接管) <<<")

                # -----------------
                #  2. 特殊状态拦截
                # -----------------
                if self.state == DroneState.FAILSAFE:
                    self.execute_failsafe()
                    continue

                if self.state == DroneState.MANUAL:
                    # 1. 更新输入状态
                    key_status = self.input_handler.process_key(key)
                    
                    # 2. 获取指令并发送给飞控
                    vx, vy, vz, yaw = self.input_handler.get_commands()
                    self.fc.move_body_frame(vx, vy, vz, 0.1, yaw)
                    
                    msg = f"MANUAL {key_status} [v:{vx:.1f},{vy:.1f}]"
                    
                    # 3. 依旧要获取画面刷新 UI
                    rgb, _ = self.fc.get_observation()
                    if rgb is not None:
                        annotated = rgb.copy()
                        cv2.putText(annotated, f"Mode: {msg}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        cv2.imshow("Drone Agent", annotated)
                    continue

                # -----------------
                #  3. 感知管线更新
                # -----------------
                rgb, depth = self.fc.get_observation()
                
                # 连接丢失处理网络
                if rgb is None:
                    self.fc.connection_fail_count += 1
                    if self.fc.connection_fail_count > 10:
                        if not self.fc.reconnect() and self.fc.connection_fail_count > MAX_CONNECTION_FAILS:
                            raise Exception("Fatal Error: Lost Connection Permanently")
                    continue
                else:
                    self.fc.connection_fail_count = 0

                # 异步推送推理帧，同时处理视觉回放
                self.perception.push_frame(rgb)
                annotated_frame, vision_data = self.perception.process_vision(rgb, depth)
                
                # -----------------
                #  4. 决策与控制分发
                # -----------------
                vx, vy_world, z_val, yaw_val = 0, 0, -2.0, 0
                obstacle_msg = "SAFE"
                
                avoid_active = vision_data["avoid_active"]
                global_min = vision_data["global_min_dist"]
                vz = vision_data["vz_suggest"]
                hint = vision_data["hint"]
                
                if self.state == DroneState.RTH:
                    # 读取归位相对坐标
                    pos = self.fc.get_position()
                    dx = self.home_pos[0] - pos.x_val
                    dy = self.home_pos[1] - pos.y_val
                    dist = np.sqrt(dx*dx + dy*dy)
                    
                    # RTH HUD 面板指示器计算
                    h, w, _ = rgb.shape
                    target_yaw = np.arctan2(dy, dx)
                    q = self.fc.get_orientation()
                    _, _, curr_yaw = airsim.to_eularian_angles(q)
                    
                    # 归一化角差
                    diff_yaw = target_yaw - curr_yaw
                    diff_yaw = (diff_yaw + np.pi) % (2*np.pi) - np.pi
                    
                    # 绘制指引箭头
                    hud_x = int(w//2 + 80 * np.sin(diff_yaw))
                    hud_y = int(h//2 - 80 * np.cos(diff_yaw))
                    cv2.arrowedLine(annotated_frame, (w//2, h//2), (hud_x, hud_y), (255, 255, 0), 3)
                    cv2.putText(annotated_frame, f"HOME {dist:.1f}m", (hud_x, hud_y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # 抵达目标区
                    if dist < 3.0: 
                        print("!!! 已抵达初始起飞点位置，准备完成 !!!")
                        break 
                    
                    # 防陷入卡死检测点
                    if self.check_failsafe(dist): 
                        continue

                    # -- 势场引力计算：利用 PID 平滑趋向目标点 --
                    # error 等于机头偏离家距离的角度差异（度）
                    attraction_yaw_rate = self.rth_yaw_pid.compute(np.degrees(diff_yaw))

                    # -- 引力与斥力的融合逻辑（带防死锁状态机制锁） --
                    # 判断当前是否处于强制避障锁定期内
                    is_evading = time.time() < self.rth_evasion_expire

                    if avoid_active or (global_min < 3.0) or is_evading:
                        # 1. 触发或刷新避障状态锁
                        if not is_evading:
                            # 一旦遇到障碍，强制锁定绕行意图 1.5 秒（忽略后续瞬间的视线开阔）
                            self.rth_evasion_expire = time.time() + 1.5
                            
                            # 决定避障切向方向：遵循 APF 斥力的自然偏转方向
                            if avoid_active and vision_data["smooth_yaw_cmd"] != 0:
                                self.rth_evasion_direction = np.sign(vision_data["smooth_yaw_cmd"])
                            else:
                                self.rth_evasion_direction = 1  # 默认向右绕行
                                
                        # 2. 避障机动执行（完全阻断由于寻找家而产生的回扯引力）
                        if global_min < 1.8:
                            # 极度危险：倒车并强力转向逃离
                            yaw_val = 40.0 * self.rth_evasion_direction
                            vx = -0.5 if global_min < 1.2 else 0.5
                            obstacle_msg = f"EMERGENCY EVADE {hint}"
                        else:
                            # 缓冲区：纯粹的切向墙面跟随（Tangent follow），放弃指向目标！
                            # 这样可以彻底打断“引力”与“斥力”的极限拉扯
                            yaw_val = 30.0 * self.rth_evasion_direction
                            safe_speed = CRUISE_SPEED * np.clip((global_min - 1.8)/2.0, 0.2, 1.0)
                            vx = safe_speed
                            obstacle_msg = f"APF TANGENT {hint}"
                            
                        # 在避障态下，使用 Body Frame 的机动控制
                        self.fc.move_body_frame(vx, 0, vz, 3.0, yaw_val)

                    else:
                        # 全局视野通畅 -> 直线返航追寻引力原点
                        # 无需 Body Frame，可以通过设定目标定点角度平滑飞过去
                        yaw_val = np.degrees(target_yaw) 
                        safe_speed = CRUISE_SPEED
                        if abs(np.degrees(diff_yaw)) < 45:
                            vx = (dx/dist) * safe_speed
                            vy_world = (dy/dist) * safe_speed
                            
                        self.fc.move_global_z(vx, vy_world, z_val, 3.0, yaw_val)
                        obstacle_msg = f"PID TRACK {dist:.1f}m"

                elif self.state == DroneState.CRUISE:
                    safe_speed = CRUISE_SPEED * np.clip((min(vision_data["closest_obj_dist"], global_min) - 2.0)/4.0, 0.2, 1.0)
                    
                    if avoid_active:
                        # 仅处理 APF 障碍排斥势场
                        yaw_val = vision_data["smooth_yaw_cmd"]
                        vx = 0.5 if global_min > 1.5 else -0.5
                        obstacle_msg = f"APF DODGE {hint}"
                    else:
                        vx, yaw_val = safe_speed, 0
                        
                    obstacle_msg += hint
                    self.fc.move_body_frame(vx, 0, vz, 3.0, yaw_val)

                # -----------------
                #  5. 数据遥测与绘图
                # -----------------
                print(f"[{self.state.name}] Msg: {obstacle_msg:<25} | Vz suggest: {vz:.1f}")
                cv2.putText(annotated_frame, f"Mode: {self.state.name}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Drone Agent", annotated_frame)
                
                # -----------------
                #  6. 频率限制 (防止拖垮仿真器)
                # -----------------
                time.sleep(0.05) # 限制控制循环约为 20Hz

        except KeyboardInterrupt:
            print("\n[USER] 用户强制中断 (Ctrl+C)")
        except Exception as e:
            print(f"[FATAL] 未捕获严重异常: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("\n=== 正在执行安全退出流程 ===")
            
            # 1. 停止感知线程，防止后台报错
            if hasattr(self, 'perception'):
                self.perception.stop()
            
            # 2. 尝试紧急制动和降落
            if hasattr(self, 'fc'):
                try:
                    self.fc.land()
                except Exception as e:
                    print(f"[Exit] 降落流程异常: {e}")
            
            cv2.destroyAllWindows()
            print("=== 系统已安全关闭 ===")

if __name__ == "__main__":
    agent = DroneAgent()
    agent.run()
