import re
import os

def delete_lines_containing_english(filename):
    if not os.path.exists(filename):
        print(f"错误：找不到文件 {filename}")
        return

    # 生成新文件名
    name, ext = os.path.splitext(filename)
    output_filename = f"{name}_pure_chinese{ext}"
    
    print(f"正在扫描 {filename} ...")
    
    kept_count = 0
    deleted_count = 0
    
    try:
        with open(filename, 'r', encoding='utf-8') as f_in, \
             open(output_filename, 'w', encoding='utf-8') as f_out:
            
            for line in f_in:
                content = line.strip()
                if not content:
                    continue
                
                # === 核心逻辑 ===
                # 正则表达式 [a-zA-Z] 匹配任何英文字母
                # re.search 如果找到匹配项，返回 True
                if re.search(r'[a-zA-Z]', content):
                    # 包含英文，整行丢弃
                    deleted_count += 1
                    # print(f"删除: {content}") # 如果想看删了什么，取消注释这行
                else:
                    # 不包含英文，保留写入
                    f_out.write(content + '\n')
                    kept_count += 1
                    
        print("-" * 30)
        print(f"处理完毕！")
        print(f"删除了: {deleted_count} 行 (包含英文的)")
        print(f"保留了: {kept_count} 行 (不含英文的)")
        print(f"新文件: {output_filename}")
        print("-" * 30)

    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == "__main__":
    # 在这里指定你要处理的文件
    target_file = "person_clean.txt" 
    delete_lines_containing_english(target_file)