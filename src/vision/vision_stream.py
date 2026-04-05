import airsim
import cv2
import numpy as np
import time

# 连接到 AirSim
def connect_drone():
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    print("无人机已连接 & 解锁")
    return client

# 图像处理函数
def get_images(client):
    # 请求两张图：0=Scene (RGB), 1=DepthPlanar (深度图)
    responses = client.simGetImages([
        airsim.ImageRequest("0", airsim.ImageType.Scene, False, False),
        airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True)
    ])

    if not responses:
        return None, None

    # 1. 处理 RGB 图像
    response_rgb = responses[0]
    img1d = np.frombuffer(response_rgb.image_data_uint8, dtype=np.uint8)
    # reshaped to H X W X 3
    img_rgb = img1d.reshape(response_rgb.height, response_rgb.width, 3)

    # 2. 处理深度图 (返回的是 float 数组)
    response_depth = responses[1]
    img_depth = airsim.list_to_2d_float_array(response_depth.image_data_float, response_depth.width, response_depth.height)
    
    # 为了可视化，将深度图归一化到 0-255 并转为 uint8
    # 假设深度检测范围是 0-50米，超过50设为50
    img_depth[img_depth > 50] = 50
    img_depth_norm = (img_depth / 50.0) * 255
    img_depth_vis = img_depth_norm.astype(np.uint8)
    # 转为伪彩色图更好看
    img_depth_vis = cv2.applyColorMap(img_depth_vis, cv2.COLORMAP_JET)

    return img_rgb, img_depth_vis

def main():
    client = connect_drone()

    print("起飞中...")
    client.takeoffAsync().join()
    print("已起飞，开始传输视频流...")
    print("按 'q' 键退出并降落")

    # 稍微飞高一点，视野更好
    client.moveByVelocityZAsync(0, 0, -3, 2).join()

    try:
        while True:
            # 获取图像
            rgb, depth = get_images(client)

            if rgb is not None and depth is not None:
                # 显示图像
                cv2.imshow("RGB Camera", rgb)
                cv2.imshow("Depth Camera", depth)

            # 按 'q' 退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        print("降落中...")
        client.landAsync().join()
        client.armDisarm(False)
        client.enableApiControl(False)
        cv2.destroyAllWindows()
        print("程序已结束")

if __name__ == "__main__":
    main()
