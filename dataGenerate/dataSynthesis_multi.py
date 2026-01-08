'''
@File    :   dataSynthesis.py
@Time    :   2025/12/11 09:29:32
@Author  :   zhouyicheng
@Version :   1.1
@Desc    :   使用模版+元数据合成训练样本 (Movie Domain Support)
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
        # 合成数据的模板路径
        self.templatePath = templatePath
        # 合成数据的目录
        self.datasetDir = datasetDir
        # 合成数据的源语料目录
        self.baseCorpusDir = "dataGenerate/corpus"
        # 需要合成的场景,对应template.json中的意图类别
        self.intentList = [
            "query_movie_score",
            "query_movie_summary",
            "query_movie_genre",
            "query_movie_director",
            "query_movie_actors",
            "query_person_directed",
            "query_person_acted",
            "query_role_actor",
            "query_recommendation"
        ]
        
        # 槽位到语料文件的映射
        self.slot2corpus = {
            "Movie": "movie.txt",
            "Person": "person.txt",
            "Genre": "genre.txt",
            "Role": "role.txt"
        }
        self.corpus_cache = {}

    def _get_corpus_content(self, slotName):
        """获取指定槽位对应的语料内容(带缓存)"""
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

    def convert2slotLabel(self, sentence:str, slotName:str) ->str:
        """转换句子或词转换为对应的Solt标签 (保留旧方法但不使用)"""
        words = split_Mix_word(sentence)
        if "#" in sentence:     #这里#用于标记slot位置，无特殊意义。
            slotLabel = [slotName  if word!="#" else word for word in words]
        else:
            slotLabel = [f"B-{slotName}" if i==0 else f"I-{slotName}" for i in range(len(words))]
        return " ".join(slotLabel)
    
    def __generate_label(self, corpusList, intent, intentTemplates, sampleN, corpusName, slotDict):
        """生成标签数据 (支持多槽位)"""
        samples = []
        
        # 确定当前正在遍历的语料对应哪个槽位 (例如 movie.txt -> Movie)
        current_slot_key = None
        for k, v in self.slot2corpus.items():
            if v == corpusName:
                current_slot_key = k
                break
        
        for item in tqdm(corpusList, desc=f"{intent}-{corpusName}"):
            item = item.strip("-").strip()
            if not item: continue
            
            # 筛选包含当前槽位的模板 (如果已知当前槽位)
            valid_templates = intentTemplates
            if current_slot_key:
                valid_templates = [t for t in intentTemplates if f"{{{current_slot_key}}}" in t]
                if not valid_templates: valid_templates = intentTemplates # Fallback
            
            template = random.choice(valid_templates)
            
            # 解析模板中的所有槽位
            # e.g. "{Movie}是不是{Genre}片" -> ["", "{Movie}", "是不是", "{Genre}", "片"]
            parts = re.split(r"(\{[a-zA-Z0-9_]+\})", template)
            
            final_words = []
            final_labels = []
            
            for part in parts:
                if not part: continue
                
                match = re.match(r"\{([a-zA-Z0-9_]+)\}", part)
                if match:
                    slot_name = match.group(1)
                    
                    # 确定实体值
                    entity_value = "UNK"
                    if slot_name == current_slot_key:
                        # 如果是当前循环的主槽位，使用当前的 item
                        entity_value = item
                    else:
                        # 如果是其他槽位，随机采样对应的语料
                        others = self._get_corpus_content(slot_name)
                        entity_value = random.choice(others)
                    
                    if slot_name not in slotDict:
                        slotDict[slot_name] = None
                        
                    # 分词并生成标签
                    w = split_Mix_word(entity_value)
                    l = [f"B-{slot_name}"] + [f"I-{slot_name}"] * (len(w) - 1)
                    final_words.extend(w)
                    final_labels.extend(l)
                else:
                    # 普通文本
                    w = split_Mix_word(part)
                    l = ["O"] * len(w)
                    final_words.extend(w)
                    final_labels.extend(l)
            
            # 重构文本 (处理英文空格问题)
            sample_text = ""
            for i, w in enumerate(final_words):
                sample_text += w
                if i < len(final_words) - 1:
                    # 简单启发式：如果当前词和下一词都是英文/数字，加空格
                    if re.match(r'[a-zA-Z0-9]', w) and re.match(r'[a-zA-Z0-9]', final_words[i+1]):
                        sample_text += " "
            
            # 校验分词一致性 (防止拼接后分词结果变化导致标签对不上)
            if len(split_Mix_word(sample_text)) != len(final_labels):
                continue
                
            samples.append((intent, sample_text, " ".join(final_labels)))
            
            if len(samples) >= sampleN:
                break
        return samples
    
    def __synthsis_training_data(self, templateDict:Dict, slotDict:Dict, intent:str, sampleN:int=10) -> List:
        """自动合成意图识别和槽位填充的数据和标签"""
        datalist = []
        synthesisDict = templateDict[intent]
        intentTemplates = synthesisDict["template"]
        intentCorpusNames = synthesisDict["corpus"]
        
        for corpusName in intentCorpusNames:
            corpusPath = os.path.join(self.baseCorpusDir, corpusName)
            assert os.path.exists(corpusPath), f"Not found {corpusPath}, please check."
            with open(corpusPath, 'r', encoding='utf-8') as f: corpusList = f.readlines()
            samples = self.__generate_label(corpusList, intent, intentTemplates, sampleN, corpusName, slotDict)
            # 合并多个源数据合成的数据
            datalist += samples
        return datalist
    
    def __split_dataset(self, datalist:List, testRatio=0.1) -> Tuple[List, List, List]:
        """train:dev:test = 8:1:1 """
        random.shuffle(datalist)
        
        n = int(testRatio * len(datalist))
        testList = datalist[:n]
        devList  = datalist[n:2*n]
        trainList = datalist[2*n:]
        return trainList, devList, testList
    
    def __call__(self, sampleN:int, *args: Any, **kwds: Any) -> None:
        assert os.path.exists(self.templatePath), f"Not found {self.templatePath}."
        with open(self.templatePath, encoding='utf-8') as f: templateDict = json.load(f)
        
        # 合成每个任务场景的数据
        trainset, devset, testset = [],[],[]
        slotDict = {}
        for intent in self.intentList:
            assert templateDict.get(intent), f"Not found [{intent}] in {self.templatePath}"
            datalist = self.__synthsis_training_data(templateDict,slotDict, intent,sampleN)
            trainList, devList, testList = self.__split_dataset(datalist)
            print(f"intent={intent},totalN={len(datalist)}, #trainList={len(trainList)},#devList={len(devList)}, #testlist={len(testList)}")
            
            trainset += trainList; devset+=devList; testset += testList
        print(f"#trainset={len(trainset)}, #devset={len(devset)}, #testset={len(testset)}")
        
        # save all dataset
        random.shuffle(trainset); random.shuffle(devset); random.shuffle(testset)
        for mode in ["train", "dev", "test"]:
            outdir = os.path.join(self.datasetDir, mode)
            os.makedirs(outdir, exist_ok=True)
            for i, filename in enumerate(["label", "seq.in", "seq.out"]):
                with open(os.path.join(outdir, filename), "w", encoding='utf-8') as f:
                    f.write("\n".join([item[i] for item in eval(f"{mode}set")]))
        # save intent and slot label
        intentList = ["UNK"] + self.intentList
        slotList   = ["PAD","UNK","O"] 
        for slot in slotDict.keys():
            slotList += [f"B-{slot}", f"I-{slot}"]
        with open(os.path.join(self.datasetDir,"intent_label.txt"), "w", encoding='utf-8') as f:
            f.write("\n".join(intentList))
        with open(os.path.join(self.datasetDir,"slot_label.txt"), "w", encoding='utf-8') as f:
            f.write("\n".join(slotList))
        print(f"output dir = {self.datasetDir}")

if __name__=="__main__":
    """Usage
        python3 dataGenerate/dataSynthesis.py
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--templatePath", type=str, default="data/templates/template.json",
                        help="预定义模板路径")
    parser.add_argument("--datasetDir", type=str, default="data/generalQA",
                        help="预定义模板路径")
    parser.add_argument("--sampleN", type=int, default=10000,
                        help="每个源数据采样的样本数")
    args = parser.parse_args()
    datasynObj = DataSynthesis(args.templatePath, args.datasetDir)
    datasynObj(args.sampleN)