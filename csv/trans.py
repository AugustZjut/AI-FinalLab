import pandas as pd

# 读取 CSV 文件
act_df = pd.read_csv('act.csv')
genre_df = pd.read_csv('genre.csv')
movie_df = pd.read_csv('movie.csv')
person_df = pd.read_csv('person.csv')

# 1. 处理电影名 (movie.txt)
# 综合 movie.csv 和 act.csv，确保包含所有出现的电影
movies = set(movie_df['title'].dropna())
if 'movie' in act_df.columns:
    movies.update(act_df['movie'].dropna())
movies = sorted(list(movies))

# 2. 处理人物 (person.txt) - [严格限制]
# 仅使用 person.csv 的 name 列
persons = sorted(list(set(person_df['name'].dropna())))

# 3. 处理角色名 (role.txt)
# 使用 act.csv 的 role 列
roles = set()
if 'role' in act_df.columns:
    roles.update(act_df['role'].dropna())
roles = sorted(list(roles))

# 4. 处理电影类型 (genre.txt) - [严格限制]
# 仅使用 genre.csv 的 name 列
genres = sorted(list(set(genre_df['name'].dropna())))

# 写入 .txt 文件
with open('movie.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(movies))

with open('person.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(persons))

with open('role.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(roles))

with open('genre.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(genres))

print("转换完成！")
print(f"生成的条目数 -> 电影: {len(movies)}, 人物: {len(persons)}, 角色: {len(roles)}, 类型: {len(genres)}")