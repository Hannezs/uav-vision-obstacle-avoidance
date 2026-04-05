import time
from src.config import (MANUAL_SPEED_XY, MANUAL_SPEED_Z_UP, MANUAL_SPEED_Z_DOWN, 
                        MANUAL_YAW_RATE, MANUAL_CMD_DURATION)

class InputHandler:
    """
    负责处理用户键盘输入并转换为飞行控制指令。
    包含按键映射、指令平滑和自动阻尼逻辑。
    """
    def __init__(self):
        # 手动控制状态记录
        self.cmd_expire_time = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.yaw = 0.0
        
    def process_key(self, key):
        """
        解析单次按键输入，更新内部控制状态。
        
        Args:
            key (int): cv2.waitKey 返回的按键码
            
        Returns:
            str: 当前按下的按键描述或状态信息
        """
        # 如果未接收到任何按键 (255 是 OpenCV waitKey 的无按键返回值)
        if key == 255:
            # 检查指令是否过期，过期则自动回中（阻尼效果）
            if time.time() > self.cmd_expire_time:
                self.vx, self.vy, self.vz, self.yaw = 0.0, 0.0, 0.0, 0.0
            return "HOVER"
            
        key_char = chr(key).lower() if key < 255 else ''
        
        # 指令映射
        #前后
        if key_char == 'w': self.vx = MANUAL_SPEED_XY
        elif key_char == 's': self.vx = -MANUAL_SPEED_XY
        else: self.vx = 0.0
        
        # 左右
        if key_char == 'a': self.vy = -MANUAL_SPEED_XY
        elif key_char == 'd': self.vy = MANUAL_SPEED_XY
        else: self.vy = 0.0

        # 上下 (NED坐标系: 负为上)
        if key_char == 'i': self.vz = MANUAL_SPEED_Z_UP 
        elif key_char == 'k': self.vz = MANUAL_SPEED_Z_DOWN
        else: self.vz = 0.0
        
        # 旋转
        if key_char == 'j': self.yaw = -MANUAL_YAW_RATE
        elif key_char == 'l': self.yaw = MANUAL_YAW_RATE
        else: self.yaw = 0.0
        
        # 检测到有效控制键，重置过期计时器
        if key_char in ['w','s','a','d','i','k','j','l']:
            self.cmd_expire_time = time.time() + MANUAL_CMD_DURATION
            return f"KEY: {key_char.upper()}"
            
        return "UNKNOWN"

    def get_commands(self):
        """获取当前的控制指令 [vx, vy, vz, yaw]"""
        return self.vx, self.vy, self.vz, self.yaw
