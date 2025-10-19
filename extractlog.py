def extract_lines_with_pattern(filename, pattern):
    """
    从文件中提取包含指定模式的所有行
    """
    result = []
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            for line in file:
                if pattern in line:
                    result.append(line.strip())
        return result
    except FileNotFoundError:
        print(f"错误：文件 '{filename}' 未找到")
        return []
    except Exception as e:
        print(f"处理文件时出错：{str(e)}")
        return []

# 使用示例
if __name__ == "__main__":
    log_filename = "/mnt/hdd2/Projects_dai/Projects_dai/RAPNBench/surgical_phase_recognition/benmarking_algorithms/SVTAS/train_svtas_new.log"  # 替换为你的日志文件名
    target_pattern = "31mEND"
    # target_pattern = "CLASSWISE"  # 替换为你想要匹配的模式
    
    # 提取符合条件的行
    matched_lines = extract_lines_with_pattern(log_filename, target_pattern)
    
    # 打印结果
    print(f"找到 {len(matched_lines)} 行包含 '{target_pattern}':")
    for line in matched_lines:
        print(line)
    
    # # 可选：将结果保存到新文件
    # if matched_lines:
    #     with open("extracted_lines.log", 'w', encoding='utf-8') as outfile:
    #         for line in matched_lines:
    #             outfile.write(line + '\n')
    #     print(f"\n结果已保存到 extracted_lines.log")