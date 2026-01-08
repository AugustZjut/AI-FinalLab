import re

def clean_role_file(input_filename, output_filename):
  """
  读取role.txt文件，删除包含英文字符的行，将纯中文行写入新文件。

  Args:
    input_filename: 输入文件名
    output_filename: 输出文件名
  """

  print(f"开始处理 {input_filename} ...")
  kept_count = 0
  deleted_count = 0

  try:
    with open(input_filename, 'r', encoding='utf-8') as f_in, \
         open(output_filename, 'w', encoding='utf-8') as f_out:

      for line in f_in:
        line = line.strip()
        if not line:
          continue

        # 使用正则表达式检查是否包含英文字符 [a-zA-Z]
        if re.search(r'[a-zA-Z]', line):
          deleted_count += 1
          # print(f"删除包含英文的行: {line}") # 调试用
        else:
          f_out.write(line + '\n')
          kept_count += 1

    print(f"处理完成！")
    print(f"保留行数: {kept_count}")
    print(f"删除行数: {deleted_count}")
    print(f"结果已保存至: {output_filename}")

  except FileNotFoundError:
    print(f"错误: 未找到文件 {input_filename}")
  except Exception as e:
    print(f"发生错误: {e}")

# 执行函数
input_file = 'role.txt'
output_file = 'role_cleaned_no_english.txt'
clean_role_file(input_file, output_file)