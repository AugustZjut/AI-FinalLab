# -*- encoding: utf-8 -*-
'''
@File    :   dataSynthesis_multi.py
@Time    :   2025/12/11 09:29:32
@Author  :   zhouyicheng
@Version :   1.2 (Fixed Data Leakage)
@Desc    :   使用模版+元数据合成训练样本 (Template Split Version)
'''

import os, sys
sys.path.insert(0, os.getcwd())
import re
import random
import json
import argparse
from tqdm import tqdm
from typing import List, Dict, Any, Tuple

from utils import split_Mix_word

random.seed(10010)

class DataSynthesis:
    def __init__(self, templatePath:str, datasetDir:str) -> None:
        self.templatePath = templatePath
        self.datasetDir = datasetDir
        self.baseCorpusDir = "dataGenerate/corpus"
        # ...
        self.intentList = [
            "query_movie_score",
            "query_movie_summary",
            "query_movie_genre",
            "query_movie_director",
            "query_movie_actors",
            "query_person_directed",
            "query_person_acted",
            "query_actor_by_role",
            "query_role_by_actor",
            "query_recommendation"
        ]
        
        self.slot2corpus = {
            "Movie": "movie.txt",
            "Person": "person.txt",
            "Genre": "genre.txt",
            "Role": "role.txt"
        }
        self.corpus_cache = {}

    def _get_corpus_content(self, slotName):
        if slotName not in self.corpus_cache:
            corpusName = self.slot2corpus.get(slotName)
            if not corpusName:
                return ["UNK"]
            path = os.path.join(self.baseCorpusDir, corpusName)
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    self.corpus_cache[slotName] = [line.strip() for line in f if line.strip()]
            else:
                self.corpus_cache[slotName] = ["UNK"]
        return self.corpus_cache[slotName]

    def __generate_label(self, corpusList, intent, intentTemplates, sampleN, corpusName, slotDict):
        """核心生成逻辑"""
        samples = []
        if not intentTemplates:
            return samples

        current_slot_key = None
        for k, v in self.slot2corpus.items():
            if v == corpusName:
                current_slot_key = k
                break
        
        # 这里的 desc 稍微改一下，避免进度条太多
        for item in corpusList:
            item = item.strip("-").strip()
            if not item: continue
            
            # 筛选适用模板
            valid_templates = intentTemplates
            if current_slot_key:
                # 优先使用包含当前实体槽位的模板
                filtered = [t for t in intentTemplates if f"{{{current_slot_key}}}" in t]
                if filtered: 
                    valid_templates = filtered
            
            template = random.choice(valid_templates)
            
            # 解析模板
            parts = re.split(r"(\{[a-zA-Z0-9_]+\})", template)
            final_words = []
            final_labels = []
            
            for part in parts:
                if not part: continue
                match = re.match(r"\{([a-zA-Z0-9_]+)\}", part)
                if match:
                    slot_name = match.group(1)
                    entity_value = "UNK"
                    if slot_name == current_slot_key:
                        entity_value = item
                    else:
                        others = self._get_corpus_content(slot_name)
                        entity_value = random.choice(others)
                    
                    if slot_name not in slotDict:
                        slotDict[slot_name] = None
                        
                    w = split_Mix_word(entity_value)
                    l = [f"B-{slot_name}"] + [f"I-{slot_name}"] * (len(w) - 1)
                    final_words.extend(w)
                    final_labels.extend(l)
                else:
                    w = split_Mix_word(part)
                    l = ["O"] * len(w)
                    final_words.extend(w)
                    final_labels.extend(l)
            
            # 简单空格处理
            sample_text = ""
            for i, w in enumerate(final_words):
                sample_text += w
                if i < len(final_words) - 1:
                    if re.match(r'[a-zA-Z0-9]', w) and re.match(r'[a-zA-Z0-9]', final_words[i+1]):
                        sample_text += " "
            
            if len(split_Mix_word(sample_text)) != len(final_labels):
                continue
                
            samples.append((intent, sample_text, " ".join(final_labels)))
            if len(samples) >= sampleN:
                break
        return samples
    
    def _generate_data_with_templates(self, intent, templates, corpusNames, slotDict, sampleN):
        """新方法：指定模板生成数据"""
        datalist = []
        for corpusName in corpusNames:
            corpusPath = os.path.join(self.baseCorpusDir, corpusName)
            if not os.path.exists(corpusPath): continue
            
            with open(corpusPath, 'r', encoding='utf-8') as f: 
                corpusList = f.readlines()
            
            # 如果样本数很多，随机采样一部分语料进行生成，避免每次都取前几行
            if len(corpusList) > sampleN:
                corpusList = random.sample(corpusList, sampleN)

            samples = self.__generate_label(corpusList, intent, templates, sampleN, corpusName, slotDict)
            datalist += samples
        return datalist

    def __call__(self, sampleN:int, *args: Any, **kwds: Any) -> None:
        assert os.path.exists(self.templatePath), f"Not found {self.templatePath}."
        with open(self.templatePath, encoding='utf-8') as f: templateDict = json.load(f)
        
        trainset, devset, testset = [], [], []
        slotDict = {}
        
        print(f"{'='*20} Start Generating (Template Split Strategy) {'='*20}")
        
        for intent in self.intentList:
            if not templateDict.get(intent): continue
            
            synthesisDict = templateDict[intent]
            all_templates = synthesisDict["template"]
            corpus_names = synthesisDict["corpus"]
            
            # === 核心修改：切分模板 ===
            # 确保随机性
            random.shuffle(all_templates)
            
            n_total = len(all_templates)
            # 预留至少1个模板给测试集和验证集（如果总数够的话）
            n_test = max(1, int(n_total * 0.2)) # 测试集占比 20%
            n_dev = max(1, int(n_total * 0.1))  # 验证集占比 10%
            n_train = n_total - n_test - n_dev
            
            # 边界情况处理：如果模板太少(<3)，则不得不重复使用
            if n_train < 1:
                print(f"[Warning] Intent {intent} has too few templates ({n_total}). Splitting disabled.")
                train_tmpls = dev_tmpls = test_tmpls = all_templates
            else:
                test_tmpls = all_templates[:n_test]
                dev_tmpls = all_templates[n_test : n_test+n_dev]
                train_tmpls = all_templates[n_test+n_dev :]
            
            print(f"Intent: {intent} | Templates: Train={len(train_tmpls)}, Dev={len(dev_tmpls)}, Test={len(test_tmpls)}")

            # 分别生成数据
            # 注意：sampleN 是针对每个语料文件的采样上限，这里分别传递
            train_data = self._generate_data_with_templates(intent, train_tmpls, corpus_names, slotDict, sampleN)
            dev_data = self._generate_data_with_templates(intent, dev_tmpls, corpus_names, slotDict, sampleN // 5) # 验证集可以少一点
            test_data = self._generate_data_with_templates(intent, test_tmpls, corpus_names, slotDict, sampleN // 5) # 测试集可以少一点
            
            trainset += train_data
            devset += dev_data
            testset += test_data

        print(f"Total: #train={len(trainset)}, #dev={len(devset)}, #test={len(testset)}")
        
        # 保存前再次打乱数据顺序（不影响已经切分好的集合归属）
        random.shuffle(trainset)
        random.shuffle(devset)
        random.shuffle(testset)
        
        for mode, dataset in zip(["train", "dev", "test"], [trainset, devset, testset]):
            outdir = os.path.join(self.datasetDir, mode)
            os.makedirs(outdir, exist_ok=True)
            for i, filename in enumerate(["label", "seq.in", "seq.out"]):
                with open(os.path.join(outdir, filename), "w", encoding='utf-8') as f:
                    f.write("\n".join([item[i] for item in dataset]))
                    
        # 保存标签文件
        intentList = ["UNK"] + self.intentList
        slotList   = ["PAD","UNK","O"] 
        for slot in slotDict.keys():
            slotList += [f"B-{slot}", f"I-{slot}"]
        with open(os.path.join(self.datasetDir,"intent_label.txt"), "w", encoding='utf-8') as f:
            f.write("\n".join(intentList))
        with open(os.path.join(self.datasetDir,"slot_label.txt"), "w", encoding='utf-8') as f:
            f.write("\n".join(slotList))
        print(f"Data generation complete. Output dir = {self.datasetDir}")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--templatePath", type=str, default="data/templates/template.json")
    parser.add_argument("--datasetDir", type=str, default="data/generalQA")
    parser.add_argument("--sampleN", type=int, default=3000, help="Samples per corpus file")
    args = parser.parse_args()
    
    datasynObj = DataSynthesis(args.templatePath, args.datasetDir)
    datasynObj(args.sampleN)