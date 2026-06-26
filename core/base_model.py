#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型服务统一抽象基类
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseModel(ABC):
    """模型服务抽象基类"""

    def __init__(self, model_path: str, device: str = "cpu"):
        """初始化模型

        Args:
            model_path: 模型路径
            device: 运行设备
        """
        self.model_path = model_path
        self.device = device
        self.model = None

    @abstractmethod
    def load_model(self) -> None:
        """加载模型"""
        pass

    @abstractmethod
    def predict(self, inputs: Any) -> Any:
        """预测推理

        Args:
            inputs: 输入数据

        Returns:
            预测结果
        """
        pass

    @abstractmethod
    def batch_predict(self, inputs: List[Any]) -> List[Any]:
        """批量预测推理

        Args:
            inputs: 输入数据列表

        Returns:
            预测结果列表
        """
        pass

    def is_loaded(self) -> bool:
        """检查模型是否已加载"""
        return self.model is not None

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "model_path": self.model_path,
            "device": self.device,
            "is_loaded": self.is_loaded(),
        }