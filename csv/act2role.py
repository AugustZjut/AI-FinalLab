import pandas as pd
import re

def convert_csv_to_role_txt(csv_path, output_txt_path):
    # 1. 读取 CSV
    df = pd.read_csv(csv_path)
    
    # 用于存储所有清洗后的角色名（自动去重）
    unique_roles = set()
    
    # 2. 定义核心清洗函数
    def process_cell(text):
        if pd.isna(text):
            return
        
        # A. 拆分多角色 (以 / 分割)
        raw_items = str(text).split('/')
        
        for item in raw_items:
            # B. 基础清理
            role = item.strip()
            
            # C. 暴力去括号 (只要遇到括号，后面全砍掉)
            # 解决 "(uncredited", "(少年", "(voice)" 等
            role = re.sub(r'\(.*', '', role)
            role = re.sub(r'（.*', '', role)
            
            # D. 去除引号
            role = role.replace("'", "").replace('"', "")
            
            # E. 去除年龄/状态描述 (针对你的数据特点)
            # 中文描述
            role = re.sub(r'\d+[-]?\d*岁的', '', role) # 去除 "13-14岁的"
            role = re.sub(r'\d+[-]?\d*年', '', role)   # 去除 "20年"
            role = re.sub(r'，\d+岁.*', '', role)      # 去除 "，10岁..."
            
            # 英文前缀 (保留核心名)
            # 比如 "Young Forrest" -> "Forrest"
            age_prefixes = ['Young ', 'Old ', 'Teen ', 'Child ', 'Baby ', 'Adult ']
            for prefix in age_prefixes:
                if role.lower().startswith(prefix.lower()):
                    role = role[len(prefix):]
            
            # F. 中英文分离 (关键步骤)
            # 尝试提取中文部分
            zh_match = re.search(r'([\u4e00-\u9fa5·：]+)', role)
            
            if zh_match:
                zh_name = zh_match.group(1).strip()
                # 如果中文名有效，加入集合
                if 1 < len(zh_name) < 15:
                    unique_roles.add(zh_name)
                
                # 剩余部分作为英文名处理
                en_name = role.replace(zh_match.group(0), '').strip()
                if 1 < len(en_name) < 30 and not en_name.isdigit():
                    unique_roles.add(en_name)
            else:
                # 纯英文或数字情况
                clean_en = role.strip()
                # 过滤纯数字和过短/过长的噪音
                if 1 < len(clean_en) < 30 and not clean_en.isdigit():
                    unique_roles.add(clean_en)

    # 3. 逐行处理
    for raw_role in df['role']:
        process_cell(raw_role)
    
    # 4. 排序并写入 txt
    # 排序是为了保持文件的一致性，方便对比
    sorted_roles = sorted(list(unique_roles))
    
    with open(output_txt_path, 'w', encoding='utf-8') as f:
        for r in sorted_roles:
            f.write(r + '\n')
            
    print(f"转换完成！共提取 {len(sorted_roles)} 个唯一角色名。")
    print(f"文件已保存至: {output_txt_path}")

# --- 使用示例 ---
# 假设你的文件名为 act.csv
convert_csv_to_role_txt('act.csv', 'role.txt')