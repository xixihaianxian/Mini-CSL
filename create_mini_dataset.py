import shutil
import pandas as pd
import random
from loguru import logger
from typing import List,Dict
import numpy as np
import os
from collections import defaultdict
from glob import glob
import shutil

random.seed(42)

# 选择数据
def chooses_indices(function):
    def wrapper(dataset_dir:str,*args,**kwargs):
        number,shuffle,dataset_type=function(dataset_dir,*args,**kwargs)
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
                row_index=group_by_translator.groups[name]
                indexes=random.choices(row_index,k=number)
                # 打乱顺序
                if shuffle:
                    random.shuffle(indexes)
                collection[name]=df.iloc[indexes]
            return collection
    return wrapper

# 选择一个固定的数
@ chooses_indices
def fixed_number(dataset_dir:str,number:int,shuffle:bool,limit:int=None,dataset_type:str="train"):
    # 判断number是否合规
    if limit is not None:
        if number>limit:
            logger.error(f"Quantity exceeds the limit!")
            exit(1)
    return number,shuffle,dataset_type

# 随机一个数
@ chooses_indices
def random_number(dataset_dir:str,min_number:int,max_number:int,shuffle:bool,limit:int=None,dataset_type:str="train"):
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

# 创建label文件
def create_label_file(collect:Dict[str,pd.DataFrame],path:str=None,dataset_type:str="train"):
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
def create_label_dir(dataset_dir:str,min_number:int,max_number:int,number:int=4,shuffle:bool=True,is_random:bool=True):
    origin_label_path=os.path.join(dataset_dir,"label")
    label_files=glob(f"{origin_label_path}/*")
    for label_file in label_files:
        df=pd.read_csv(label_file)
        translator = df.groupby(by="Translator", axis=0)
        size=translator.size().values
        limit=np.min(size)
        dataset_type=os.path.splitext(os.path.basename(label_file))[0]
        if is_random:
            collect=random_number(dataset_dir=dataset_dir,min_number=min_number,max_number=max_number,
                          shuffle=shuffle,dataset_type=dataset_type)
        else:
            collect=fixed_number(dataset_dir=dataset_dir,number=number,shuffle=shuffle,limit=limit,
                                 dataset_type=dataset_type)
        create_label_file(collect,dataset_type=dataset_type)

# 创建video file
def create_video_file(intent_dir:str,origin_dir:str=None,label_path=None):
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

if __name__=="__main__":
    create_video_dir("mini_csl","CE-CSL","./mini_csl/label")