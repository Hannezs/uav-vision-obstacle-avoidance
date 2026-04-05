import os

def generate_copyright_source_doc(src_dir, output_file):
    print(f"正在扫描目录: {src_dir}")
    lines_count = 0
    with open(output_file, 'w', encoding='utf-8') as out_f:
        # 手动指定顺序，确保主入口在前
        files_to_process = [
            os.path.join('src', 'main.py'),
            os.path.join('src', 'config.py'),
            os.path.join('src', 'control', 'semantic_avoidance.py'),
            os.path.join('src', 'control', 'pid_controller.py'),
            os.path.join('src', 'control', 'states.py'),
            os.path.join('src', 'control', 'input_handler.py'),
            os.path.join('src', 'vision', 'perception.py'),
            os.path.join('src', 'vision', 'object_detection.py'),
            os.path.join('src', 'vision', 'vision_stream.py'),
            os.path.join('src', 'simulation', 'airsim_client.py'),
            os.path.join('src', 'simulation', 'flight_controller.py')
        ]
        
        for filepath in files_to_process:
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as in_f:
                    lines = in_f.readlines()
                    for line in lines:
                        # 过滤掉纯空行，符合软著代码紧凑的要求
                        if line.strip():  
                            out_f.write(line)
                            lines_count += 1
            else:
                print(f"文件未找到(跳过): {filepath}")
                
    print(f"\n成功生成软著申请源码文档: {output_file}")
    print(f"共提取了 {lines_count} 行有效代码。")
    print(f"软著要求每页约50行，预计生成 {lines_count // 50} - {(lines_count // 50) + 1} 页。")

if __name__ == "__main__":
    generate_copyright_source_doc('src', 'docs/source_code_for_copyright.txt')
