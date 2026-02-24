# 代码确实写的有点屎山了💔

import pandas as pd
import random
from loguru import logger
from typing import List,Dict
import numpy as np
import os
from collections import defaultdict
from glob import glob
import shutil
from argparse import ArgumentParser

# 设置随机种子
random.seed(42)

# 选择数据
def chooses_indices(function):
    def wrapper(dataset_dir:str,*args,**kwargs):
        number,shuffle,dataset_type=function(dataset_dir,*args,**kwargs) # 这里其实需要修改，因为会导致每一个translator抽取的label数量相同
        if not os.path.exists(dataset_dir):
            logger.error(f"Current directory not exists {dataset_dir}!")
            return False
        else:
            collection=defaultdict(int)
            label_path=os.path.join(dataset_dir,"label",f"{dataset_type}.csv")
            if not os.path.exists(label_path):
                logger.error(f"Not exists {label_path}!")
                exit(1)
            df=pd.read_csv(label_path,sep=",")
            group_by_translator=df.groupby(by="Translator",axis=0)
            for name,data in group_by_translator:
                row_index=group_by_translator.groups[name].tolist()
                # 获取某个翻译员下的视频数
                row_len=len(row_index)
                if number>row_len:
                    logger.warning(f"The number drawn exceeds the maximum limit, The {name} translator in the {dataset_type} folder has only {row_len} videos!")
                    indexes=random.sample(row_index,k=row_len)
                else:
                    indexes=random.sample(row_index,k=number)
                # 打乱顺序
                if shuffle:
                    random.shuffle(indexes)
                collection[name]=df.iloc[indexes]
            return collection
    return wrapper

# 选择一个固定的数
@ chooses_indices
def fixed_number(dataset_dir:str,number:int,shuffle:bool,limit:int=None,dataset_type:str="train"):
    r"""
    :param dataset_dir: 原始数据的目录
    :param number: 需要抽取的label数目
    :param shuffle: 是否随机
    :param limit: 限制最大的抽取数量
    :param dataset_type: 数据集类型
    :return: number，shuffle，dataset_type
    """
    # 判断number是否合规
    if limit is not None:
        if number>limit:
            logger.error(f"Quantity exceeds the limit!")
            exit(1)
    return number,shuffle,dataset_type

# 随机一个数
@ chooses_indices
def random_number(dataset_dir:str,min_number:int,max_number:int,shuffle:bool,limit:int=None,dataset_type:str="train"):
    r"""
    :param dataset_dir: 原始数据的目录
    :param min_number: 最少抽取的数量
    :param max_number: 最大的抽数量
    :param shuffle: 是否随机
    :param limit: 限制最大抽取数量
    :param dataset_type: 数据集类型
    :return: number，shuffle，dataset_type
    """
    # 判断下限是否合规
    if min_number==0:
        logger.warning(f"The lower limit should ideally not be zero!")
    # 判断上限是否合规
    if limit is not None:
        if max_number>limit:
            logger.error(f"The upper limit exceeds the maximum limit!")
            exit(1)
    # 判断大小关系是否吻合
    if max_number<min_number:
        logger.error(f"The upper limit cannot be less than the lower limit!")
        exit(1)
    numbers=np.arange(start=min_number,stop=max_number+1,dtype=np.int32)
    # 随机挑选数量
    number=random.choice(numbers)
    return number,shuffle,dataset_type

# 随机抽取数字改
def random_number_c(min_number:int,max_number:int,limit:int=None)->int:
    if min_number == 0:
        logger.warning(f"The lower limit should ideally not be zero!")
    # 判断上限是否合规
    if limit is not None:
        if max_number > limit:
            logger.error(f"The upper limit exceeds the maximum limit!")
            exit(1)
    # 判断大小关系是否吻合
    if max_number < min_number:
        logger.error(f"The upper limit cannot be less than the lower limit!")
        exit(1)
    numbers = np.arange(start=min_number, stop=max_number + 1, dtype=np.int32)
    # 随机挑选数量
    number = random.choice(numbers)
    return number


# 抽取索引改
def random_chooses_indices_c(dataset_dir:str,dataset_type:str,min_number:int,max_number:int,shuffle:bool=True,set_limit:bool=True):
    if not os.path.exists(dataset_dir):
        logger.error(f"Current directory not exists {dataset_dir}!")
        return False
    else:
        collection = defaultdict(int)
        label_path = os.path.join(dataset_dir, "label", f"{dataset_type}.csv")
        if not os.path.exists(label_path):
            logger.error(f"Not exists {label_path}!")
            exit(1)
        df = pd.read_csv(label_path, sep=",")
        group_by_translator = df.groupby(by="Translator", axis=0)
        for name,data in group_by_translator:
            row_index=group_by_translator.groups[name].tolist()
            index_len=len(row_index)
            if set_limit:
                number=random_number_c(min_number=min_number,max_number=max_number,limit=index_len)
            else:
                number=random_number_c(min_number=min_number,max_number=max_number,limit=None)
            if number>index_len:
                indexes=random.sample(row_index,k=index_len)
            else:
                indexes=random.sample(row_index,k=number)
            if shuffle:
                random.shuffle(indexes)
                collection[name]=df.iloc[indexes]
        return collection

# 创建label文件
def create_label_file(collect:Dict[str,pd.DataFrame],path:str=None,dataset_type:str="train"):
    r"""
    :param collect: 各个translator对应的文件列表
    :param path: 存放文件的路径
    :param dataset_type: 数据集类型
    :return: None
    """
    if collect==False:
        logger.error(f"Data directory does not exist!")
        exit(1)
    # 字典判空
    if not collect:
        logger.error(f"Collect is empty!")
        exit(1)
    dataframe_list=collect.values()
    local_data=pd.concat(dataframe_list,axis=0,ignore_index=True)
    if path is not None:
        # 目录名
        dir_name = os.path.dirname(path)
        # 文件名
        file_name = os.path.basename(path)
        # 如果目录不存在就创建目录
        if not os.path.exists(dir_name) and dir_name:
            os.makedirs(dir_name)
    else:
        label_dir=os.path.join("mini_csl","label")
        os.makedirs(label_dir,exist_ok=True)
        path = os.path.join("mini_csl", "label", f"{dataset_type}.csv")
    local_data.to_csv(path,index=False)
    logger.info(f"{path} written successfully!")

# 创建所有label csv
def create_label_dir(dataset_dir:str,min_number:int,max_number:int,number:int=4,shuffle:bool=True,is_random:bool=True,change_random:bool=False,limit:int=None):
    origin_label_path=os.path.join(dataset_dir,"label")
    label_files=glob(f"{origin_label_path}/*")
    for label_file in label_files:
        df=pd.read_csv(label_file)
        translator = df.groupby(by="Translator", axis=0)
        size=translator.size().values
        limit=np.min(size) # 默认的限制
        dataset_type=os.path.splitext(os.path.basename(label_file))[0]
        if is_random:
            if not change_random:
                collect=random_number(dataset_dir=dataset_dir,min_number=min_number,max_number=max_number,
                              shuffle=shuffle,limit=limit,dataset_type=dataset_type)
            else:
                if limit is None:
                    collect=random_chooses_indices_c(dataset_dir,dataset_type,min_number,max_number,shuffle,set_limit=True)
                else:
                    collect = random_chooses_indices_c(dataset_dir, dataset_type, min_number, max_number, shuffle, set_limit=False)
        else:
            collect=fixed_number(dataset_dir=dataset_dir,number=number,shuffle=shuffle,limit=limit,
                                 dataset_type=dataset_type)
        # path...
        create_label_file(collect,path=None,dataset_type=dataset_type)

# 创建video file
def create_video_file(intent_dir:str,origin_dir:str=None,label_path=None):
    r"""
    :param intent_dir: 目标目录
    :param origin_dir: 原始的数据目录
    :param label_path: 标签的地址
    :return: None
    """
    if label_path is None:
        label_path=os.path.join("mini_csl","label","train.csv")
    if origin_dir is None:
        origin_dir="CE-CSL"
    if not os.path.exists(origin_dir):
        logger.error(f"Not exists {origin_dir}!")
        exit(1)
    if not os.path.exists(intent_dir):
        os.makedirs(intent_dir,exist_ok=True)
    df=pd.read_csv(label_path,sep=",")
    dataset_type=os.path.splitext(os.path.basename(label_path))[0]
    # 遍历所有数据
    for number,translator in df[["Number","Translator"]].values:
        video_path=os.path.join(origin_dir,"video",dataset_type,translator,f"{number}.mp4")
        intent_path=os.path.join(intent_dir,"video",dataset_type,translator,f"{number}.mp4")
        intent_dirname=os.path.dirname(intent_path)
        if not os.path.exists(intent_dirname):
            os.makedirs(intent_dirname)
        try:
            shutil.copy2(video_path,intent_path)
            logger.info(f"{number}.mp4 transfer successful!")
        except Exception as error:
            logger.error(f"{number}.mp4 transfer fail!")
            exit(1)

# 创建video目录
def create_video_dir(intent_dir:str,origin_dir:str,label_dir:str):
    label_paths=glob(f"{label_dir}/*")
    for label_path in label_paths:
        create_video_file(intent_dir, origin_dir, label_path)

def main():
    parser=ArgumentParser(description="create mini CE-CSL Dataset!")
    parser.add_argument("--random","-r",action='store_true',dest="random",help="random make label number!")
    parser.add_argument("--min",default=1,type=int,dest="min",help="Minimum selectable quantity")
    parser.add_argument("--max",default=4,type=int,dest="max",help="Maximum extraction quantity")
    parser.add_argument("--number","-n",default=2,type=int,dest="number",help="Fixed extraction quantity")
    parser.add_argument("--shuffle","-s",action="store_true",dest="shuffle",help="Shuffle the order")
    parser.add_argument("--intent","-i",default="mini_csl",type=str,dest="intent",help="Target Directory")
    parser.add_argument("--origin_dir","-o",default="CE-CSL",type=str,dest="origin_dir",help="Origin Directory")
    parser.add_argument("--label_dir","-l",default="./mini_csl/label",type=str,dest="label_dir",help="Label Directory")
    parser.add_argument("--change","-c",action="store_false",dest="change",help="Whether to use the improved method")
    args=parser.parse_args()
    if os.path.exists(args.intent):
        shutil.rmtree(args.intent)
        logger.info(f"The {args.intent} directory has been cleared")
    create_label_dir(dataset_dir=args.origin_dir,min_number=args.min,max_number=args.max,number=args.number,shuffle=args.shuffle,is_random=args.random,change_random=args.change)
    create_video_dir(intent_dir=args.intent,origin_dir=args.origin_dir,label_dir=args.label_dir)
    # 简短的指令
    # python create_mini_dataset.py -rsc
    # 完整指令（需要根据实际更改）
    # python create_mini_dataset.py -rsc -o CE-CSL -i mini_csl -l ./mini_csl/label --min 1 --max 4 -n 2

if __name__=="__main__":
    # create_video_dir("mini_csl","CE-CSL","./mini_csl/label")
    main()