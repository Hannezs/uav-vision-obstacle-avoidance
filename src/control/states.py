from enum import Enum

class DroneState(Enum):
    """
    无人机飞行状态机枚举
    """
    IDLE = 0         # 怠速
    TAKEOFF = 1      # 正在起飞
    CRUISE = 2       # 自动巡航 (含语义避障)
    RTH = 3          # 自动返航 (Return to Home)
    FAILSAFE = 4     # 失控保护/防卡死爬升机制
    LANDING = 5      # 正在降落
    MANUAL = 6       # 玩家手动控制模式
