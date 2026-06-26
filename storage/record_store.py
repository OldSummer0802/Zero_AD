#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测记录存储实现模块 - 内存存储

基于Python字典实现的轻量级内存键值存储，继承自BaseStore抽象基类。
适用于运行时临时数据缓存，提供快速读写访问。
"""

from typing import Any, Dict, List, Optional
from .base_store import BaseStore


class RecordStore(BaseStore):
    """
    检测记录内存存储类

    使用Python字典作为底层存储结构，实现BaseStore定义的所有接口。

    内存存储的用途：
    1. 运行时临时数据缓存：存储检测过程中的中间结果和状态
    2. 会话级数据管理：保存当前检测会话的配置和上下文
    3. 性能优化：避免频繁读写数据库，提升访问速度

    生命周期说明：
    - 存储数据仅存在于内存中，与进程生命周期一致
    - 程序退出或实例被销毁时，所有数据将丢失
    - 不适用于需要持久化保存的数据
    """

    def __init__(self):
        """
        初始化内存存储

        创建一个空的字典作为底层存储容器。
        """
        # 底层存储容器：使用字典实现键值对存储
        self._storage: Dict[str, Any] = {}

    def save(self, key: str, data: Any) -> bool:
        """
        保存数据到内存存储中

        Args:
            key: 数据键，字符串类型，用于唯一标识数据
            data: 数据内容，支持任意Python数据类型

        Returns:
            bool: 保存成功返回True，发生异常时返回False
        """
        try:
            # 直接赋值到字典中，若键已存在则覆盖原有值
            self._storage[key] = data
            return True
        except Exception:
            # 捕获所有异常，返回失败状态
            return False

    def get(self, key: str, default: Any = None) -> Any:
        """
        根据键从内存存储中获取数据

        Args:
            key: 数据键
            default: 键不存在时返回的默认值，默认为None

        Returns:
            Any: 键对应的数据内容；若键不存在则返回default值
        """
        # 使用字典的get方法，避免KeyError异常
        return self._storage.get(key, default)

    def delete(self, key: str) -> bool:
        """
        根据键从内存存储中删除数据

        Args:
            key: 要删除的数据键

        Returns:
            bool: 删除成功返回True；键不存在返回False
        """
        # 先检查键是否存在，避免del抛出KeyError
        if key in self._storage:
            del self._storage[key]
            return True
        return False

    def exists(self, key: str) -> bool:
        """
        检查指定键是否存在于内存存储中

        Args:
            key: 要检查的数据键

        Returns:
            bool: 键存在返回True，不存在返回False
        """
        # 使用in操作符检查字典中是否存在该键
        return key in self._storage

    def list_keys(self, pattern: Optional[str] = None) -> List[str]:
        """
        列出内存存储中所有的数据键

        Args:
            pattern: 键名匹配模式，当前实现暂不支持模式匹配，
                     传入此参数不影响返回结果，始终返回全部键

        Returns:
            List[str]: 所有数据键的列表
        """
        # 将字典的键视图转换为列表返回
        return list(self._storage.keys())

    def clear(self) -> bool:
        """
        清空内存存储中的所有数据

        Returns:
            bool: 清空成功返回True，发生异常时返回False
        """
        try:
            # 调用字典的clear方法清空所有数据
            self._storage.clear()
            return True
        except Exception:
            # 捕获所有异常，返回失败状态
            return False

    def get_all(self) -> Dict[str, Any]:
        """
        获取内存存储中的所有数据（浅拷贝）

        Returns:
            Dict[str, Any]: 所有数据的字典副本。
                           注意：返回的是浅拷贝，修改返回值中的可变对象可能影响原始数据
        """
        # 使用copy方法返回字典的浅拷贝，防止外部直接修改内部存储
        return self._storage.copy()

    def get_count(self) -> int:
        """
        获取内存存储中的记录数量

        Returns:
            int: 当前存储的数据记录总数
        """
        # 返回字典的长度，即键值对的数量
        return len(self._storage)
