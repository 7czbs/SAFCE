"""
加载数据集
"""
import os
from typing import Any
import yaml
import pandas as pd
import numpy as np
from scipy.special import softmax

class DatasetLoader:
    def __init__(self, config_path: str):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件路径 {config_path} 不存在")
        with open(config_path, "r", encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"数据集路径 {self.dataset_path} 不存在")
        self.data_frame = pd.read_csv(self.dataset_path)

        self._validate_config()


    @property
    def dataset_name(self) -> str:
        return self.config['dataset']['name']
    
    @property
    def dataset_path(self) -> str:
        return self.config['dataset']['annotation_file']

    @property
    def image_src(self) -> str:
        return self.config["dataset"]["image_src"]
    
    @property
    def groups(self) -> dict:
        return self.config['dataset']['groups']

    def group_infos(self, group_name: str) -> dict[str, Any]:
        return self.groups[group_name]

    @property
    def image_names(self) -> list[str]:
        return list(self.data_frame["image"])

    @property
    def group_names(self) -> list[str]:
        return list(self.groups.keys())

    def get_ground_truth(self, group_name: str) -> np.ndarray:
        if group_name == "all":
            return self.data_frame.iloc[:, 1:].values.astype(int)

        if group_name not in self.groups:
            raise ValueError(f"标签组 {group_name} 不存在")

        return self.data_frame[group_name].values.astype(int)

    def _validate_config(self):
        required_fileds = ['name', 'annotation_file', 'image_src', 'groups']
        for filed in required_fileds:
            if filed not in self.config['dataset']:
                raise KeyError(f"缺少字段：{filed}")

        group_fields = ['topic', 'candidates', 'explanations']
        for group_name in self.group_names:
            if group_name not in self.data_frame.columns:
                raise ValueError(f"配置文件中的名称【{group_name}】与标注文件中的不符")
            # 验证标签组结构
            for field in group_fields:
                if field not in self.group_infos(group_name):
                    raise KeyError(f"标签组缺少字段：{field}")

from pathlib import Path
from loguru import logger

class ProbMatrixLoader:

    def __init__(
            self,
            vlm_only_path: str,
            vlm_llm_path: str,
            group_name: str,
            exclude_classes: list[int],
            exclude_samples: list[int],
            anno_file: str,
    ):
        self.vlm_only_path = Path(vlm_only_path)
        self.vlm_llm_path = Path(vlm_llm_path)
        self.group_name = group_name
        self.exclude_classes = exclude_classes
        self.exclude_samples = exclude_samples
        self.anno_file = anno_file
        self.model_seq = []

        assert self.vlm_only_path.exists()
        assert self.vlm_llm_path.exists()

        assert (self.vlm_only_path / f'{group_name}').exists()
        assert (self.vlm_llm_path / f"{group_name}").exists()

        self.raw_prob_matrix = self._raw_prob_matrix()
        self._G, self._N, self._K = self.raw_prob_matrix.shape
        self._C = None
        self.filtered_matrix, self._gt = self.classes_filter(exclude_samples)

    def _raw_prob_matrix(self) -> np.ndarray:
        matrix = []

        vlm_only_path = self.vlm_only_path / self.group_name
        for item in vlm_only_path.iterdir():
            if item.is_file() and 'prob_matrix' in item.name:
                matrix.append(np.load(item.resolve()))
                self.model_seq.append(item.name.replace('_prob_matrix.npy', ''))

        vlm_llm_path = self.vlm_llm_path / self.group_name
        for item in vlm_llm_path.iterdir():
            if item.is_file() and 'prob_matrix' in item.name:
                matrix.append(np.load(item.resolve()))
                self.model_seq.append(item.name.replace('_prob_matrix.npy', ''))

        return np.array(matrix)

    def classes_filter(self, exclude_samples: list=[]) -> np.ndarray:
        df = pd.read_csv(self.anno_file)
        df = df[:10000]
        # 要删除的样本索引
        rows_to_delete = []
        rows_to_delete.extend(exclude_samples)
        for cls in self.exclude_classes:
            rows_to_delete.extend(df[df[self.group_name] == cls].index.tolist())
        rows_to_delete = list(set(rows_to_delete))
        self._C = self._K - len(self.exclude_classes)
        self._N -= len(rows_to_delete)

        # 过滤出真实标签
        gt = df[self.group_name].drop(rows_to_delete).to_numpy()
        f_matrix = np.delete(self.raw_prob_matrix, rows_to_delete, axis=1)
        self.rows_to_delete = rows_to_delete
        assert gt.shape[0] == f_matrix.shape[1]
        
        return f_matrix, gt
    
    @property
    def prob_matrix(self):
        return self.filtered_matrix
    
    @property
    def groud_truth(self):
        return self._gt
    
    @property
    def N(self):
        return self._N
    
    @property
    def G(self):
        return self._G
    
    @property
    def K(self):
        return self._K

    @property
    def C(self):
        return self._C

    def get_cluster_data(self, process_type: str):
        if process_type == 'flat':
            # 将 G × N × K 拉展为 N × KG
            return self.prob_matrix.transpose(1, 0, 2).reshape(self._N, -1)
        elif process_type == 'overlay':
            # 将 G 个 N × K 叠加
            matrix = np.zeros((self._N, self._K))
            for g in range(self._G):
                matrix += self.prob_matrix[g]
            matrix /= self._G
            return matrix

    def calculate_lm_acc(self):
        vlm_only_path = self.vlm_only_path / self.group_name
        vlm_llm_path = self.vlm_llm_path / self.group_name

        for path in [vlm_only_path, vlm_llm_path]:
            for item in path.iterdir():
                if item.is_file() and 'answers' in item.name:
                    answers = np.load(item.resolve())
                    np.delete(answers, self.rows_to_delete)
                    acc = np.mean(answers == self._gt)
                    print(f"{item.name}: {acc}")
