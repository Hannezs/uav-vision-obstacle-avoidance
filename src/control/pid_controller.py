import time

class PIDController:
    """
    通用增量/位置式 PID 控制器 (防积分饱和)
    常用于飞行器航向(Yaw)和速度平滑控制
    """
    def __init__(self, kp, ki, kd, max_out=100.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_out = max_out
        
        self.prev_error = 0
        self.integral = 0
        self.last_time = time.time()
        
    def compute(self, error):
        """
        根据当前误差计算 PID 补偿输出
        error: 目标值与当前值的偏差
        """
        now = time.time()
        dt = now - self.last_time
        if dt <= 0:
            dt = 1e-4 # 避免除零
            
        # 积分积累
        self.integral += error * dt
        
        # 积分限幅 (Anti-windup: 防止长时间积累导致松开摇杆还在转)
        if self.max_out > 0:
            i_limit = self.max_out / self.ki if self.ki > 0 else 0
            self.integral = max(min(self.integral, i_limit), -i_limit)
            
        # 微分 (变化率)
        derivative = (error - self.prev_error) / dt
        
        # 计算合力
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        
        # 输出限幅
        if self.max_out > 0:
            output = max(min(output, self.max_out), -self.max_out)
            
        self.prev_error = error
        self.last_time = now
        
        return output
        
    def reset(self):
        """重置控制器记忆状态 (比如模式切换时调用)"""
        self.prev_error = 0
        self.integral = 0
        self.last_time = time.time()
