import os

# 获取项目根目录 (f:\STRP)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 资源路径配置
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

# 飞行与避障参数配置
SAFE_DISTANCE = 5.0          # 触发避障的安全距离 (米)
CRUISE_SPEED = 2.0           # 默认巡航速度 (m/s)
AVOID_YAW_RATE = 40.0        # 基础避障旋转速度 (deg/s)
MAX_YAW_RATE = 80.0          # 最大偏航角速度限制 (deg/s)

# =========================
# 视觉感知 & APF 参数
# =========================
YOLO_CONF_THRESHOLD = 0.5    # YOLO 置信度阈值
DEPTH_PROCESSING_SCALE = 0.5 # 深度图处理缩放倍率 (0.5即像素数减少为1/4)
APF_SECTOR_COUNT = 5         # 深度图水平分扇区数量
# 扇区角度分布 (对应5个扇区)
APF_SECTOR_ANGLES = [-40, -20, 0, 20, 40] 

# APF 力场系数
APF_WALL_COEFF = 2.5            # 墙体排斥系数
APF_WALL_FRONT_MULTIPLIER = 2.0 # 正前方墙体排斥倍率
APF_OBJECT_ROI_SCALE = 0.3      # 物体ROI采样比例
APF_OBJECT_COEFF = 5.0          # 语义物体排斥系数
APF_OBJECT_HEADON_MULTIPLIER = 2.5 # 正对物体排斥倍率

# =========================
# PID 控制参数
# =========================
PID_KP = 40.0
PID_KI = 0.5
PID_KD = 5.0
PID_MAX_OUT = 40.0           # PID 最大输出限制

# =========================
# 手动控制参数
# =========================
MANUAL_SPEED_XY = 2.0       # 水平移动速度 (m/s)
MANUAL_SPEED_Z_UP = -1.5    # 上升速度 (m/s, NED坐标系负为上)
MANUAL_SPEED_Z_DOWN = 1.5   # 下降速度 (m/s)
MANUAL_YAW_RATE = 30.0      # 偏航速度 (deg/s)
MANUAL_CMD_DURATION = 0.2   # 单次按键指令持续时间 (s)

# =========================
# 系统配置
# =========================
MAX_CONNECTION_FAILS = 50    # 最大重连失败次数阈值
YOLO_INFERENCE_TIMEOUT = 0.1 # 推理队列超时时间
