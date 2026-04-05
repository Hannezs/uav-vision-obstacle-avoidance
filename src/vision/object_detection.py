import airsim
import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time

# --------------------------
# 配置参数
# --------------------------
MODEL_PATH = "yolov8n.pt"  # 首次运行时会自动下载
CONF_THRESHOLD = 0.5       # 置信度阈值 (只显示 >50%把握的物体)

def connect_drone():
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    print("无人机已连接 & 解锁")
    return client

def get_rgb_image(client):
    """只请求 RGB 图像用于检测"""
    responses = client.simGetImages([
        airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
    ])

    if not responses:
        return None

    response = responses[0]
    img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
    
    # 确保图像数据完整
    if img1d.size != response.width * response.height * 3:
        return None
        
    img_rgb = img1d.reshape(response.height, response.width, 3)
    return img_rgb

def main():
    # 1. 加载 YOLO 模型
    print(f"正在加载 YOLOv8 模型 ({MODEL_PATH})...")
    # 检查 GPU 是否可用
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"推理设备: {device.upper()}")
    
    try:
        model = YOLO(MODEL_PATH)
        model.to(device)
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 2. 连接无人机
    client = connect_drone()
    
    print("起飞中...")
    client.takeoffAsync().join()
    
    # 飞到一个合适的高度
    client.moveByVelocityZAsync(0, 0, -5, 4).join() # 飞得稍微高一点，速度4m/s
    print("开始目标检测任务... (点击视频窗口并按 'q' 退出)")

    try:
        while True:
            start_time = time.time()
            
            # A. 获取图像
            frame = get_rgb_image(client)
            if frame is None:
                continue

            # B. YOLO 推理
            # verbose=False 不在终端打印每一帧的检测结果
            results = model(frame, conf=CONF_THRESHOLD, verbose=False)
            
            # C. 绘制结果
            # results[0].plot() 会返回已经在图像上画好框的 numpy 数组
            annotated_frame = results[0].plot()

            # 计算 FPS
            fps = 1.0 / (time.time() - start_time)
            cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # D. 显示画面
            cv2.imshow("Drone Vision (YOLOv8)", annotated_frame)

            # 按键检测
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"运行中出错: {e}")
    finally:
        print("正在降落...")
        client.landAsync().join()
        client.armDisarm(False)
        client.enableApiControl(False)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
