#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
存储抽象基类模块

定义统一的存储接口规范，所有存储实现（内存存储、数据库存储等）都必须遵循此接口。
采用抽象基类（ABC）设计模式，确保存储层的可替换性和扩展性。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseStore(ABC):
    """
    存储抽象基类

    定义键值存储的通用接口，所有具体存储实现必须继承此类并实现所有抽象方法。
    设计目的：
    1. 统一存储操作接口，便于上层业务代码调用
    2. 支持多种存储后端（内存、数据库、文件等）的无缝切换
    3. 便于单元测试时使用Mock存储
    """

    @abstractmethod
    def save(self, key: str, data: Any) -> bool:
        """
        保存数据到存储中

        Args:
            key: 数据键，用于唯一标识一条数据记录
            data: 数据内容，可以是任意可序列化的数据类型

        Returns:
            bool: 保存成功返回True，失败返回False

        Raises:
            具体实现可能抛出的异常应由子类定义
        """
        pass

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """
        根据键获取数据

        Args:
            key: 数据键
            default: 当键不存在时返回的默认值，默认为None

        Returns:
            Any: 键对应的数据内容；若键不存在则返回default值
        """
        pass

    @abstractmethod
    def delete(self, key: str) -> bool:
        """
        根据键删除数据

        Args:
            key: 要删除的数据键

        Returns:
            bool: 删除成功返回True；键不存在或删除失败返回False
        """
        pass

    @abstractmethod
    def exists(self, key: str) -> bool:
        """
        检查指定键是否存在

        Args:
            key: 要检查的数据键

        Returns:
            bool: 键存在返回True，不存在返回False
        """
        pass

    @abstractmethod
    def list_keys(self, pattern: Optional[str] = None) -> List[str]:
        """
        列出所有数据键

        Args:
            pattern: 可选的键名匹配模式，用于过滤结果；
                     为None时返回所有键。具体匹配规则由实现类决定。

        Returns:
            List[str]: 符合条件的键名列表
        """
        pass

    @abstractmethod
    def clear(self) -> bool:
        """
        清空存储中的所有数据

        Returns:
            bool: 清空成功返回True，失败返回False

        Warning:
            此操作不可逆，会删除所有存储的数据，请谨慎使用
        """
        pass
