import os
import torch
import numpy as np
from neo4j import GraphDatabase
from utils import init_logger, load_tokenizer, get_intent_labels, get_slot_labels, MODEL_CLASSES, split_Mix_word

# ================= 配置区域 =================
# 请根据您的 Neo4j 数据库实际情况修改
NEO4J_URI = "bolt://localhost:16101"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "@ZycKykBcc123"  # 修改为您的密码

MODEL_DIR = "./out/movie_model"
# ===========================================

class JointBERTService:
    """
    负责加载模型并进行 NLU (自然语言理解)
    """
    def __init__(self, model_dir):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f">>> 正在加载模型，使用设备: {self.device} ...")

        # 1. 加载训练参数
        try:
            self.args = torch.load(os.path.join(model_dir, 'training_args.bin'))
            # 修正路径，确保指向当前模型目录
            self.args.model_dir = model_dir
            # 修正数据目录，确保能找到 label 文件
            self.args.data_dir = "./data" 
        except Exception as e:
            raise Exception(f"加载 training_args.bin 失败: {e}")

        # 2. 加载标签列表
        self.intent_labels = get_intent_labels(self.args)
        self.slot_labels = get_slot_labels(self.args)
        self.pad_token_label_id = self.args.ignore_index

        # 3. 加载分词器 (如果本地没有 vocab.txt，会自动联网下载)
        self.tokenizer = load_tokenizer(self.args)

        # 4. 加载模型结构和权重
        model_class = MODEL_CLASSES[self.args.model_type][1]
        self.model = model_class.from_pretrained(
            model_dir,
            args=self.args,
            intent_label_lst=self.intent_labels,
            slot_label_lst=self.slot_labels
        )
        self.model.to(self.device)
        self.model.eval()
        print(">>> 模型加载成功！")

    def predict(self, text):
        """
        输入: 用户的问题 (str)
        输出: (intent, slots_dict)
        """
        # 1. 文本预处理 (使用项目自带的 split_Mix_word 处理中英混合)
        if self.args.task == "generalQA":
            words = split_Mix_word(text.strip())
        else:
            words = text.strip().split()

        # 2. 构造 Input Features
        tokens = []
        slot_label_mask = []
        for word in words:
            word_tokens = self.tokenizer.tokenize(word)
            if not word_tokens:
                word_tokens = [self.tokenizer.unk_token]
            tokens.extend(word_tokens)
            # 标记 mask: 第一个 token 参与计算，后面的 padding
            slot_label_mask.extend([self.pad_token_label_id + 1] + [self.pad_token_label_id] * (len(word_tokens) - 1))

        # 截断与填充
        special_tokens_count = 2
        if len(tokens) > self.args.max_seq_len - special_tokens_count:
            tokens = tokens[: (self.args.max_seq_len - special_tokens_count)]
            slot_label_mask = slot_label_mask[:(self.args.max_seq_len - special_tokens_count)]

        tokens += [self.tokenizer.sep_token]
        slot_label_mask += [self.pad_token_label_id]
        tokens = [self.tokenizer.cls_token] + tokens
        slot_label_mask = [self.pad_token_label_id] + slot_label_mask

        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * len(input_ids)

        # Padding
        padding_length = self.args.max_seq_len - len(input_ids)
        input_ids += [self.tokenizer.pad_token_id] * padding_length
        attention_mask += [0] * padding_length
        token_type_ids += [0] * padding_length
        slot_label_mask += [self.pad_token_label_id] * padding_length

        # 转 Tensor
        input_ids_t = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        attention_mask_t = torch.tensor([attention_mask], dtype=torch.long).to(self.device)
        token_type_ids_t = torch.tensor([token_type_ids], dtype=torch.long).to(self.device)

        # 3. 模型推理
        with torch.no_grad():
            # 参考 predict.py 的调用方式
            inputs = {
                "input_ids": input_ids_t,
                "attention_mask": attention_mask_t,
                "intent_label_ids": None,
                "slot_labels_ids": None
            }
            if self.args.model_type != "distilbert":
                inputs["token_type_ids"] = token_type_ids_t
            
            outputs = self.model(**inputs)
            _, (intent_logits, slot_logits) = outputs[:2]

        # 4. 解析结果
        # 意图
        intent_idx = np.argmax(intent_logits.detach().cpu().numpy(), axis=1)[0]
        intent = self.intent_labels[intent_idx]

        # 实体
        if self.args.use_crf:
            slot_preds = np.array(self.model.crf.decode(slot_logits))
        else:
            slot_preds = np.argmax(slot_logits.detach().cpu().numpy(), axis=2)
        slot_preds = slot_preds[0]

        # 提取实体词
        extracted_slots = {}
        curr_entity_tokens = []
        curr_entity_type = None

        # 修复：直接遍历 tokens，遇到 [SEP] 停止
        # 从 1 开始跳过 [CLS]
        for i in range(1, len(tokens)): 
            token = tokens[i]
            if token == self.tokenizer.sep_token:
                break
                
            pred_id = slot_preds[i]
            label = self.slot_labels[pred_id]

            if label.startswith("B-"):
                if curr_entity_type:
                    self._add_slot(extracted_slots, curr_entity_type, curr_entity_tokens)
                curr_entity_type = label[2:]
                curr_entity_tokens = [token]
            elif label.startswith("I-") and curr_entity_type == label[2:]:
                curr_entity_tokens.append(token)
            else:
                if curr_entity_type:
                    self._add_slot(extracted_slots, curr_entity_type, curr_entity_tokens)
                    curr_entity_type = None
                    curr_entity_tokens = []
        
        # 处理最后一个实体
        if curr_entity_type:
            self._add_slot(extracted_slots, curr_entity_type, curr_entity_tokens)

        print("\n[DEBUG NLU Detail]")
        for t, p in zip(tokens, slot_preds):
            if t in ['[CLS]', '[SEP]', '[PAD]']: continue
            print(f"{t}: {self.slot_labels[p]}")
        print("==================\n")

        return intent, extracted_slots

    def _add_slot(self, slots_dict, type_, tokens):
        # 还原 token 为字符串，去除 BERT 的 '##' 前缀
        text = "".join(tokens).replace("##", "")
        slots_dict[type_] = text


class KnowledgeGraphService:
    """
    负责生成 Cypher 并查询 Neo4j (采用动态构建逻辑)
    """
    def __init__(self, uri, user, password):
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password))
            # 测试连接
            with self.driver.session() as session:
                session.run("RETURN 1")
            print(">>> Neo4j 连接成功！")
        except Exception as e:
            print(f">>> Neo4j 连接失败: {e}")
            self.driver = None

    def close(self):
        if self.driver:
            self.driver.close()

    def _expand_entities(self, slots):
        """
        中间层：实体对齐
        将 NLU 识别的简短实体（如 '冯小刚'）映射为数据库中存储的完整节点名称（如 '冯小刚 Feng Xiaogang'）
        """
        if not self.driver:
            return slots
        
        # 复制一份，避免修改原字典
        aligned_slots = slots.copy()
        
        with self.driver.session() as session:
            # 1. 对齐 Person (人名)
            if 'Person' in aligned_slots:
                short_name = aligned_slots['Person']
                # 查找包含该名字的节点，取第一个
                # 注意：这里假设数据库里的名字包含中文部分，使用 CONTAINS 进行模糊查找
                cql = "MATCH (p:Person) WHERE p.name CONTAINS $name RETURN p.name LIMIT 1"
                result = session.run(cql, name=short_name).single()
                if result:
                    full_name = result[0]
                    print(f"    [实体对齐] Person: '{short_name}' -> '{full_name}'")
                    aligned_slots['Person'] = full_name
            
            # 2. 对齐 Movie (电影名)
            if 'Movie' in aligned_slots:
                short_title = aligned_slots['Movie']
                cql = "MATCH (m:Movie) WHERE m.title CONTAINS $title RETURN m.title LIMIT 1"
                result = session.run(cql, title=short_title).single()
                if result:
                    full_title = result[0]
                    print(f"    [实体对齐] Movie: '{short_title}' -> '{full_title}'")
                    aligned_slots['Movie'] = full_title


            # 3. 对齐 Role (角色) [新增部分]
            if 'Role' in aligned_slots:
                short_role = aligned_slots['Role']
                # Role 是关系上的属性，我们需要查找包含该角色名的 ACTED_IN 关系
                cql = "MATCH ()-[r:ACTED_IN]->() WHERE r.role CONTAINS $role RETURN r.role LIMIT 1"
                result = session.run(cql, role=short_role).single()
                if result:
                    full_role = result[0]
                    print(f"    [实体对齐] Role: '{short_role}' -> '{full_role}'")
                    aligned_slots['Role'] = full_role
                    
                    
        return aligned_slots

    def _build_dynamic_cypher(self, intent, slots):
        """
        核心逻辑：根据实体动态拼装 Cypher
        """
        match_clauses = ["(m:Movie)"]
        where_clauses = []
        params = {}
        
        # --- 积木 A: Person (导演/演员) ---
        if 'Person' in slots:
            # 注意：这里同时匹配 DIRECTED 和 ACTED_IN，扩大召回
            # 如果需要区分导演还是演员，可以结合 intent 判断，或者先查出来再在应用层过滤
            match_clauses.append("(p:Person)-[:DIRECTED|ACTED_IN]->(m)")
            where_clauses.append("p.name = $person_name")
            params['person_name'] = slots['Person']

        # --- 积木 B: Genre (类型) ---
        if 'Genre' in slots:
            # 修改关系名为 BELONGS_TO
            match_clauses.append("(m)-[:BELONGS_TO]->(g:Genre)")
            where_clauses.append("g.name = $genre_name")
            params['genre_name'] = slots['Genre']

        # --- 积木 C: Movie (具体电影) ---
        if 'Movie' in slots:
            # 使用 CONTAINS 进行模糊匹配，提高容错率
            where_clauses.append("m.title CONTAINS $movie_title")
            params['movie_title'] = slots['Movie']

        # --- 积木 D: Role (角色) - 特殊处理 ---
        # 如果问的是角色，通常涉及 Person 和 Movie，且需要返回关系上的属性
        if 'Role' in slots:
             # 这种情况下通常是反向查：谁演了这个角色？
             # 暂时简化处理，假设 Role 也是个过滤条件（虽然比较少见）
             pass

        # === 组装 MATCH 和 WHERE ===
        full_match = " MATCH " + " MATCH ".join(match_clauses)
        full_where = ""
        if where_clauses:
            full_where = " WHERE " + " AND ".join(where_clauses)

        # === 决定 RETURN 部分 (由 Intent 决定) ===
        return_stmt = "RETURN m.title" # 默认返回电影名
        order_by = ""

        if intent == 'query_movie_score':
            # 修改 rating 为 score
            return_stmt = "RETURN m.title, m.score"
            # 如果没有指定具体电影，按分高低排
            if 'Movie' not in slots: 
                order_by = " ORDER BY m.score DESC"
                
        elif intent == 'query_movie_genre':
            # 如果问类型，且已经匹配了 Genre 节点，直接返回 g.name
            if 'Genre' in slots:
                return_stmt = "RETURN m.title, g.name"
            else:
                # 修改关系名为 BELONGS_TO
                full_match += " MATCH (m)-[:BELONGS_TO]->(target_g:Genre)"
                return_stmt = "RETURN target_g.name"

        elif intent == 'query_movie_director':
            full_match += " MATCH (target_p:Person)-[:DIRECTED]->(m)"
            return_stmt = "RETURN target_p.name"

        elif intent == 'query_movie_actors':
            full_match += " MATCH (target_p:Person)-[:ACTED_IN]->(m)"
            return_stmt = "RETURN target_p.name"
        
        elif intent == 'query_actor_by_role':
            # 必须包含 Role 信息，Movie 是可选的辅助
            if 'Role' in slots:
                # 如果有电影名，加限定条件；如果没电影名，直接全库搜
                base_cql = "MATCH (p:Person)-[r:ACTED_IN]->(m) WHERE r.role = $role_name"
                params = {'role_name': slots['Role']}
                
                if 'Movie' in slots:
                    base_cql += " AND m.title CONTAINS $movie_title"
                    params['movie_title'] = slots['Movie']
                    
                return base_cql + " RETURN p.name, m.title", params

        elif intent == 'query_role_by_actor':
            # 必须包含 Person 和 Movie (通常查角色都需要指定电影)
            if 'Person' in slots and 'Movie' in slots:
                return (f"MATCH (p:Person)-[r:ACTED_IN]->(m) "
                        f"WHERE p.name = $person_name AND m.title CONTAINS $movie_title "
                        f"RETURN r.role"), {'person_name': slots['Person'], 'movie_title': slots['Movie']}
            
            # 如果只提供了 Person 没提供 Movie (比如“葛优演过什么角色？”)，可以返回列表
            elif 'Person' in slots:
                return (f"MATCH (p:Person)-[r:ACTED_IN]->(m) "
                        f"WHERE p.name = $person_name "
                        f"RETURN m.title, r.role"), {'person_name': slots['Person']}

        elif intent == 'query_recommendation':
            # 修改 rating 为 score
            return_stmt = "RETURN m.title, m.score"
            order_by = " ORDER BY m.score DESC"

        # === 最终组装 ===
        cql = f"{full_match}{full_where} {return_stmt}{order_by} LIMIT 10"
        return cql, params

# qa_system.py (excerpt)
    def query(self, intent, slots, return_debug=False):
        if not self.driver:
            message = "数据库未连接，无法查询。"
            if return_debug:
                return {
                    "answer": message,
                    "records": [],
                    "cypher": None,
                    "params": {},
                    "error": message,
                }
            return message

        slots = self._expand_entities(slots)

        try:
            cypher_result = self._build_dynamic_cypher(intent, slots)
        except Exception as build_err:
            message = f"构建查询语句失败: {build_err}"
            if return_debug:
                return {
                    "answer": message,
                    "records": [],
                    "cypher": None,
                    "params": {},
                    "error": message,
                }
            return message

        if isinstance(cypher_result, tuple):
            cypher, params = cypher_result
        else:
            cypher, params = cypher_result, {}

        debug_payload = {"cypher": cypher, "params": params}
        print(f"[DEBUG] Cypher: {cypher} | Params: {params}")

        try:
            with self.driver.session() as session:
                result = session.run(cypher, **params)
                records = []
                for record in result:
                    vals = [str(v) for v in record.values()]
                    records.append(" ".join(vals))
        except Exception as query_err:
            message = f"查询出错: {query_err}"
            if return_debug:
                debug_payload.update({"answer": message, "records": [], "error": message})
                return debug_payload
            return message

        if not records:
            message = "抱歉，数据库里没有找到相关信息。"
        else:
            message = "，".join(records)

        if return_debug:
            debug_payload.update({"answer": message, "records": records})
            if not records:
                debug_payload["error"] = message
            return debug_payload

        return message

def main():
    # 1. 初始化服务
    nlu_service = JointBERTService(MODEL_DIR)
    kg_service = KnowledgeGraphService(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

    print("\n" + "="*30)
    print("  电影问答系统已就绪")
    print("  输入 'q' 或 'exit' 退出")
    print("="*30 + "\n")

    try:
        while True:
            question = input("我: ")
            if question.lower() in ['q', 'exit']:
                break
            
            if not question.strip():
                continue

            # 1. NLU 识别
            intent, slots = nlu_service.predict(question)
            print(f"机器 (NLU): 意图=[{intent}]  实体={slots}")

            # 2. KG 查询
            answer = kg_service.query(intent, slots)
            print(f"机器 (回答): {answer}\n")

    finally:
        kg_service.close()

if __name__ == "__main__":
    main()