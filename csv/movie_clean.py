import re

def is_chinese(text):
    """检查字符串是否包含至少一个汉字"""
    return re.search(r'[\u4e00-\u9fa5]', text) is not None

def clean_movie_smart(input_file, output_file):
    print(f"正在智能处理 {input_file} ...")
    
    kept_count = 0
    deleted_count = 0
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f_in, \
             open(output_file, 'w', encoding='utf-8') as f_out:
            
            for line in f_in:
                line = line.strip()
                if not line: continue
                
                parts = line.split()
                target_name = None
                
                # === 核心扫描逻辑 ===
                for i, part in enumerate(parts):
                    # 只要发现这一段包含中文
                    if is_chinese(part):
                        target_name = part
                        
                        # === 特殊补救：检查前一个词是否为纯数字 ===
                        # 情况：parts=["2001", "太空漫游", ...]
                        # 此时 i=1, part="太空漫游"
                        # 我们检查 parts[0] 是不是数字，如果是，拼起来
                        if i > 0 and parts[i-1].isdigit():
                            target_name = parts[i-1] + part
                            
                        # 找到后立即停止本行扫描（假设中文名只出现一次且连在一起）
                        break
                
                # === 写入逻辑 ===
                if target_name:
                    f_out.write(target_name + '\n')
                    kept_count += 1
                else:
                    # 整行都没有中文，丢弃
                    deleted_count += 1
                    
        print(f"处理完成！")
        print(f"结果保存至: {output_file}")
        print(f"提取出中文名: {kept_count} 行")
        print(f"丢弃纯英文行: {deleted_count} 行")

    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == "__main__":
    clean_movie_smart("movie.txt", "movie_smart_final.txt")