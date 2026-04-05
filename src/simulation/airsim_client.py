import airsim
import time

def connect_to_drone():
    """
    连接到 AirSim 无人机并初始化
    """
    print("正在连接到 AirSim...")
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    print("连接成功！无人机已解锁。")
    return client

def take_off(client, target_altitude=3.0):
    """
    起飞到指定高度
    """
    print(f"起飞中，目标高度: {target_altitude}米")
    client.takeoffAsync().join()
    client.moveToZAsync(-target_altitude, 1).join() # NED坐标系，负数为向上
    print("起飞完成。")

def land(client):
    """
    降落
    """
    print("正在降落...")
    client.landAsync().join()
    client.armDisarm(False)
    client.enableApiControl(False)
    print("降落完成，已上锁。")
