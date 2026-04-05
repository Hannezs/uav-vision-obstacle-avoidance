import airsim
import numpy as np
import time

class FlightController:
    """
    负责封装与 AirSim 仿真器的交互逻辑
    处理连接、基础动作指令和传感器数据获取
    """
    def __init__(self):
        self.client = None
        self.connection_fail_count = 0
        
    def connect(self):
        """初始化建立 AirSim 连接"""
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)
        print("[FlightController] 无人机连接并解锁成功")
        
    def reconnect(self):
        """尝试重新连接（当传感器断联时）"""
        print("[System] 连接不稳定，尝试重连...")
        try:
            self.client = airsim.MultirotorClient()
            self.client.confirmConnection()
            self.client.enableApiControl(True)
            self.connection_fail_count = 0
            print("[System] 重连成功!")
            return True
        except Exception as e:
            print(f"[System] 重连失败: {e}")
            return False

    def emergency_hover(self):
        """紧急悬停：立即切断所有速度指令并制动"""
        if not self.client: return
        print("[Safety] !!! 触发紧急制动 !!!")
        try:
            # 发送零速度指令，持续 2.0 秒确保停止
            self.client.moveByVelocityAsync(0, 0, 0, 2.0).join()
        except Exception as e:
            print(f"[Safety] 制动指令发送失败: {e}")

    def get_position(self):
        """获取当前坐标"""
        if not self.client: return None
        return self.client.getMultirotorState().kinematics_estimated.position
        
    def get_orientation(self):
        """获取当前姿态四元数"""
        if not self.client: return None
        return self.client.getMultirotorState().kinematics_estimated.orientation

    def takeoff(self, altitude=-2.0):
        """执行起飞并爬升到指定 NED 高度 (默认2米)"""
        print("[FlightController] 执行起飞流程...")
        self.client.takeoffAsync().join()
        self.client.moveByVelocityZAsync(0, 0, altitude, 2).join()

    def land(self):
        """执行平稳降落流程并上锁"""
        if not self.client: return
        print("=== 正在平稳降落 ===")
        try:
            # 1. 紧急悬停制动
            self.emergency_hover()
            
            # 2. 缓慢下降到 1.5 米 (如果当前依然很高)
            state = self.client.getMultirotorState()
            current_z = state.kinematics_estimated.position.z_val
            if current_z < -1.5:
                print(f"[Flight] 当前高度 {-current_z:.1f}m，开始下降...")
                self.client.moveToZAsync(-1.5, 0.5).join()
                
            # 3. 系统 API 降落
            print("[Flight] 执行最终着陆...")
            self.client.landAsync().join()
            time.sleep(1)
            
            # 4. 上锁与释放控制权
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
            print("[OK] 已安全降落并上锁")
        except Exception as e:
            print(f"[Warning] 降落过程异常: {e}")

    def get_observation(self):
        """
        获取 RGB 与 Depth 深度图像
        带有异常捕获以防 RPC 超时崩溃
        """
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest("0", airsim.ImageType.Scene, False, False),   # RGB
                airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True)      # Depth
            ])
            
            if not responses or len(responses) < 2:
                return None, None

            # 解析RGB
            resp_rgb = responses[0]
            if resp_rgb.width == 0 or resp_rgb.height == 0: return None, None
            img1d = np.frombuffer(resp_rgb.image_data_uint8, dtype=np.uint8)
            rgb = img1d.reshape(resp_rgb.height, resp_rgb.width, 3)

            # 解析Depth
            resp_depth = responses[1]
            depth = airsim.list_to_2d_float_array(resp_depth.image_data_float, resp_depth.width, resp_depth.height)
            depth[depth > 100] = 100 # 截断远端噪声

            return rgb, depth
            
        except Exception as e:
            print(f"[Sensor Error] 获取图像失败: {e}")
            return None, None

    def move_body_frame(self, vx, vy, vz, duration, yaw_rate):
        """在机体坐标系下控制移动 (主要用于避障和手动模式)"""
        self.client.moveByVelocityBodyFrameAsync(
            float(vx), float(vy), float(vz), float(duration),
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            airsim.YawMode(True, float(yaw_rate))
        )
        
    def move_global_z(self, vx_world, vy_world, z_val, duration, yaw_val):
        """在全局坐标系下控制平移，并锁定高度 z (主要用于直线返航)"""
        self.client.moveByVelocityZAsync(
            float(vx_world), float(vy_world), float(z_val), float(duration), 
            airsim.DrivetrainType.MaxDegreeOfFreedom, 
            airsim.YawMode(False, float(yaw_val))
        )
        
    def escape_stuck(self, climb_height=2.5):
        """脱困机制：刹车并垂直爬升"""
        self.client.moveByVelocityAsync(0, 0, 0, 1.0).join() # 刹车
        curr_z = self.get_position().z_val
        self.client.moveToZAsync(curr_z - climb_height, 1.0).join() # 爬升
