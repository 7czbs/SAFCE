"""
配置加载器
"""
import os
import shutil
from pathlib import Path

import yaml
from .dataset import DatasetLoader
from .vllm_server import VLLMServerConfig

class ConfigLoader:
    def __init__(self, config_path: str):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件 {config_path} 不存在")
        self.config_path = config_path
        with open(config_path, 'r', encoding='utf-8') as file: 
            self.config = yaml.safe_load(file)

        self._validate_config()
        self._dataset_loader: DatasetLoader = DatasetLoader(self.dataset_path)
        self._exp_out_dir = Path(self.home_dir) / f"{self.output_dir}" / f"{self._dataset_loader.dataset_name}" / f"{self.exp_name}"
        self._create_dirs()
        self._backup_configs()

    @property
    def dataset(self):
        return self._dataset_loader

    @property
    def home_dir(self) -> str:
        return self.config['experiment']['home']

    @property
    def dataset_path(self) -> str:
        return self.config['experiment']['dataset']

    @property
    def exp_name(self) -> str:
        return self.config['experiment']['exp_name']

    @property
    def output_dir(self) -> str:
        return self.config['experiment']['output_dir']

    @property
    def vlm_pool(self) -> list:
        return self.config['experiment']['vlm_pool']
    
    @property
    def exp_out_dir(self) -> Path:
        return self._exp_out_dir
    
    @property
    def system_prompt(self) -> str:
        return self.config['experiment'].get('system_prompt', '')
    
    @property
    def user_prompt(self) -> str:
        return self.config['experiment'].get('user_prompt', '')
    
    @property
    def vlm_system_prompt(self) -> str:
        return self.config['experiment'].get('vlm_system_prompt', self.system_prompt)
    
    @property
    def vlm_user_prompt(self) -> str:
        return self.config['experiment'].get('vlm_user_prompt', self.user_prompt)
    
    @property
    def llm_system_prompt(self) -> str:
        return self.config['experiment'].get('llm_system_prompt', self.system_prompt)
    
    @property
    def llm_user_prompt(self) -> str:
        return self.config['experiment'].get('llm_user_prompt', self.user_prompt)

    @property
    def vlm_server_configs(self) -> list[VLLMServerConfig]:
        configs = []
        vlm_pool = self.vlm_pool

        for vlm in vlm_pool:
            config = VLLMServerConfig(
                model_name=vlm['model_name'],
                port=vlm['port'],
                local_media_path=self._dataset_loader.image_src,
                api_key="123456",
                model_type=vlm['type']
            )
            configs.append(config)
        
        return configs
    
    def _validate_config(self):
        if 'experiment' not in self.config:
            raise ValueError("配置文件缺少 'experiment' 节点")

        experiment = self.config['experiment']
        required_fields = ['home', 'dataset', 'exp_name', 'output_dir', 'vlm_pool']

        for field in required_fields:
            if field not in experiment:
                raise ValueError(f"配置文件缺少必需字段: experiment.{field}")

        if not isinstance(experiment['vlm_pool'], list) or len(experiment['vlm_pool']) == 0:
            raise ValueError("vlm_pool必须是非空列表")

        for i, vlm in enumerate(experiment['vlm_pool']):
            required_vlm_fields = ['model_name', 'port', 'type']
            for field in required_vlm_fields:
                if field not in vlm:
                    raise ValueError(f"vlm_pool[{i}]缺少必需字段: {field}")
        
        has_legacy_prompts = 'system_prompt' in experiment and 'user_prompt' in experiment
        has_vlm_llm_prompts = ('vlm_system_prompt' in experiment and 'vlm_user_prompt' in experiment and 
                              'llm_system_prompt' in experiment and 'llm_user_prompt' in experiment)
        
        if not has_legacy_prompts and not has_vlm_llm_prompts:
            raise ValueError("配置文件必须包含提示词配置：要么包含system_prompt和user_prompt，要么包含完整的VLM+LLM提示词配置")
    
    def _create_dirs(self):
        self._exp_out_dir.mkdir(parents=True, exist_ok=True)
        for group_name in self._dataset_loader.group_names:
            (self._exp_out_dir / group_name).mkdir(parents=True, exist_ok=True)

    def _backup_configs(self):
        shutil.copy(self.config_path, self._exp_out_dir / "config.yaml")
        shutil.copy(self.dataset_path, self._exp_out_dir / "dataset.yaml")