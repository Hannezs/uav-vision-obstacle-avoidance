import sys
import os
import time

# 将 src 目录添加到 Python 路径，以便导入
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from simulation.airsim_client import connect_to_drone, take_off, land

def main():
    print("=== 无人机视觉识别与避障系统 (仿真版) ===")
    print("请确保 AirSim 仿真环境 (如 Blocks.exe) 已在运行。")
    
    try:
        # 1. 连接无人机
        client = connect_to_drone()
        
        # 2. 简单的飞行测试
        print("\n即将进行飞行测试 (5秒后开始)...")
        time.sleep(2)
        
        take_off(client, target_altitude=5.0)
        
        print("悬停 5 秒...")
        time.sleep(5)
        
        land(client)
        
    except Exception as e:
        print(f"\n发生错误: {e}")
        print("如果是连接错误，请检查 AirSim 是否已启动。")

if __name__ == "__main__":
    main()
