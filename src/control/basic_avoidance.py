import airsim
import numpy as np
import cv2
import time

# --------------------------
# 避障参数配置
# --------------------------
SAFE_DISTANCE = 5.0   # 安全距离 (米)，小于此距离开始避障
FORWARD_SPEED = 2.0   # 巡航速度 (m/s)
YAW_RATE = 50         # 转向角速度 (deg/s)

def connect_drone():
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    return client

def get_depth_data(client):
    # 请求深度图 (DepthPlanar)
    responses = client.simGetImages([
        airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True)
    ])
    
    if not responses:
        return None

    response = responses[0]
    # 将原始数据转换为二维浮点数组
    img_depth = airsim.list_to_2d_float_array(response.image_data_float, response.width, response.height)
    
    # 简单的异常值过滤 (大于100米视为100米)
    img_depth[img_depth > 100] = 100
    return img_depth

def analyze_depth(depth_img):
    """
    将深度图分为 左/中/右 三个区域，计算平均距离
    """
    h, w = depth_img.shape
    
    # 简单的三等分
    w_third = w // 3
    
    left_view = depth_img[:, :w_third]
    center_view = depth_img[:, w_third:2*w_third]
    right_view = depth_img[:, 2*w_third:]
    
    # 计算平均距离
    dist_l = np.mean(left_view)
    dist_c = np.mean(center_view)
    dist_r = np.mean(right_view)
    
    return dist_l, dist_c, dist_r

def main():
    client = connect_drone()
    print("无人机已连接。")
    
    print("正在起飞...")
    client.takeoffAsync().join()
    
    # 飞到 2 米高度
    print("上升至巡航高度...")
    client.moveByVelocityZAsync(0, 0, -2, 3).join()
    
    print("自动避障模式开启！(按 Ctrl+C 或 'q' 停止)")
    
    try:
        while True:
            # 1. 获取深度数据
            depth = get_depth_data(client)
            if depth is None:
                continue

            # 2. 分析环境
            l, c, r = analyze_depth(depth)
            
            # 3. 决策逻辑
            vx = 0
            yaw = 0
            state = "UNKNOWN"
            
            if c < SAFE_DISTANCE:
                # 前方有障碍 -> 刹车并转向
                vx = 0
                state = "OBSTACLE DETECTED"
                
                # 比较左右两边的空旷程度
                if l > r:
                    # 左边更宽敞 -> 向左转 (负 Yaw)
                    yaw = -YAW_RATE
                    state += " -> TURNING LEFT"
                else:
                    # 右边更宽敞 -> 向右转 (正 Yaw)
                    yaw = YAW_RATE
                    state += " -> TURNING RIGHT"
            else:
                # 前方安全 -> 全速前进
                vx = FORWARD_SPEED
                yaw = 0
                state = "FORWARD"

            # 4. 执行控制指令 (Body Frame: 相对于机身坐标系)
            # 参数: vx, vy, vz, duration, yaw_mode
            client.moveByVelocityBodyFrameAsync(
                vx, 0, 0, 0.1, 
                yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw)
            ).join()
            
            # --- 可视化 (可选) ---
            # 归一化深度图以便显示 (0-15米映射为0-255)
            vis_depth = depth.copy()
            vis_depth = np.clip(vis_depth / 15.0 * 255, 0, 255).astype(np.uint8)
            vis_depth = cv2.applyColorMap(vis_depth, cv2.COLORMAP_JET)
            
            # 在画面上打印距离数据
            info_text = f"L:{l:.1f}m  C:{c:.1f}m  R:{r:.1f}m"
            cv2.putText(vis_depth, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(vis_depth, state, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255) if "OBSTACLE" in state else (0,255,0), 2)
            
            # 画分割线
            h, w, _ = vis_depth.shape
            cv2.line(vis_depth, (w//3, 0), (w//3, h), (200,200,200), 1)
            cv2.line(vis_depth, (2*w//3, 0), (2*w//3, h), (200,200,200), 1)
            
            cv2.imshow("Depth Avoidance", vis_depth)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n用户中断程序...")
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        print("紧急制动并降落...")
        client.moveByVelocityAsync(0,0,0, 1).join() # 刹车
        client.landAsync().join()
        client.armDisarm(False)
        client.enableApiControl(False)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
