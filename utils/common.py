#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用工具函数模块

本模块提供项目中通用的工具函数，包括时间处理、随机数生成、
数据校验、字符串处理等常用功能。所有方法均封装在 CommonHelper 类中，
以静态方法形式提供，便于统一管理和调用。

功能分类：
- 时间相关：时间戳生成、日期格式化
- 随机数相关：随机选择、随机浮点数生成
- 数据校验：必填字段验证、至少一个字段验证
- 字符串处理：字符串清理

使用示例：
    from utils.common import CommonHelper
    
    # 生成时间戳
    ts = CommonHelper.generate_timestamp()
    
    # 验证必填字段
    CommonHelper.validate_required_fields(data, ["name", "email"])
    
    # 清理字符串
    clean_text = CommonHelper.sanitize_string(text, max_length=100)
"""

import time
import random
from typing import Any, List, Dict, Optional


class CommonHelper:
    """通用工具类

    提供项目中常用的通用工具方法，所有方法均为静态方法，
    可直接通过类名调用，无需实例化。涵盖时间处理、随机数、
    数据校验、字符串处理等多种常用功能。
    """

    @staticmethod
    def generate_timestamp() -> str:
        """生成当前时间的 Unix 时间戳字符串

        获取当前时间的 Unix 时间戳（自 1970-01-01 00:00:00 UTC 起的秒数），
        并以字符串形式返回。常用于生成唯一标识、记录时间等场景。

        Returns:
            str: 当前时间的 Unix 时间戳字符串，精确到秒。

        Example:
            >>> ts = CommonHelper.generate_timestamp()
            >>> print(ts)
            '1719321600'
        """
        return str(int(time.time()))

    @staticmethod
    def format_datetime(dt: Optional[Any] = None, format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
        """格式化日期时间为指定格式的字符串

        将时间对象格式化为指定格式的字符串。如果不传入时间对象，
        则默认使用当前本地时间。

        Args:
            dt: 要格式化的时间对象，可以是 time.struct_time 或其他
                支持 strftime 的时间对象。默认为 None，表示使用当前本地时间。
            format_str: 日期时间格式字符串，使用 strftime 格式指令。
                        默认为 "%Y-%m-%d %H:%M:%S"，即：年-月-日 时:分:秒。

        Returns:
            str: 格式化后的日期时间字符串。

        Example:
            >>> CommonHelper.format_datetime()
            '2024-06-26 10:30:00'
            >>> CommonHelper.format_datetime(format_str="%Y%m%d")
            '20240626'
        """
        if dt is None:
            dt = time.localtime()
        return time.strftime(format_str, dt)

    @staticmethod
    def random_choice(items: List[Any]) -> Any:
        """从列表中随机选择一个元素

        从给定的列表中随机选择并返回一个元素。如果列表为空，返回 None。

        Args:
            items: 要从中选择的元素列表，可以包含任意类型的元素。

        Returns:
            Any: 随机选中的元素；如果列表为空，返回 None。

        Example:
            >>> CommonHelper.random_choice([1, 2, 3, 4, 5])
            3
            >>> CommonHelper.random_choice([])
            None
        """
        if not items:
            return None
        return random.choice(items)

    @staticmethod
    def random_float(min_val: float, max_val: float, decimals: int = 2) -> float:
        """生成指定范围内的随机浮点数

        在指定的最小值和最大值之间生成一个随机浮点数，并按指定的
        小数位数进行四舍五入。

        Args:
            min_val: 随机范围的最小值（包含）。
            max_val: 随机范围的最大值（包含）。
            decimals: 保留的小数位数，默认为 2。

        Returns:
            float: 生成的随机浮点数，已四舍五入到指定小数位。

        Example:
            >>> CommonHelper.random_float(0.0, 1.0)
            0.67
            >>> CommonHelper.random_float(10.0, 20.0, decimals=3)
            15.234
        """
        return round(random.uniform(min_val, max_val), decimals)

    @staticmethod
    def validate_required_fields(
        data: Dict[str, Any],
        required_fields: List[str],
        error_message: str = "缺少必填字段",
    ) -> None:
        """验证字典中是否包含所有必填字段且值不为空

        检查数据字典中指定的必填字段是否都存在且值不为空（None 或空字符串）。
        如果有缺失的字段，抛出 ValueError 异常。

        Args:
            data: 要验证的数据字典。
            required_fields: 必填字段名称的列表。
            error_message: 错误消息的前缀，默认为 "缺少必填字段"。

        Returns:
            None

        Raises:
            ValueError: 当缺少必填字段时抛出，异常信息包含所有缺失字段的名称。

        Example:
            >>> data = {"name": "张三", "email": ""}
            >>> CommonHelper.validate_required_fields(data, ["name", "email"])
            ValueError: 缺少必填字段: email
            >>> CommonHelper.validate_required_fields(data, ["name"])
            # 验证通过，无返回值
        """
        missing_fields = [field for field in required_fields if not data.get(field)]
        if missing_fields:
            raise ValueError(f"{error_message}: {', '.join(missing_fields)}")

    @staticmethod
    def validate_at_least_one_field(
        data: Dict[str, Any],
        fields: List[str],
        error_message: str = "至少需要一个字段",
    ) -> None:
        """验证字典中至少有一个指定字段的值不为空

        检查数据字典中指定的字段列表里，是否至少有一个字段存在且值不为空。
        如果所有指定字段都为空，抛出 ValueError 异常。

        Args:
            data: 要验证的数据字典。
            fields: 要检查的字段名称列表。
            error_message: 错误消息，默认为 "至少需要一个字段"。

        Returns:
            None

        Raises:
            ValueError: 当所有指定字段都为空时抛出。

        Example:
            >>> data = {"name": "", "email": "test@example.com"}
            >>> CommonHelper.validate_at_least_one_field(data, ["name", "email"])
            # 验证通过，无返回值
            >>> data2 = {"name": "", "email": ""}
            >>> CommonHelper.validate_at_least_one_field(data2, ["name", "email"])
            ValueError: 至少需要一个字段
        """
        has_value = any(data.get(field) for field in fields)
        if not has_value:
            raise ValueError(error_message)

    @staticmethod
    def sanitize_string(text: str, max_length: Optional[int] = None) -> str:
        """清理字符串，去除首尾空白并可限制最大长度

        对输入字符串进行清理操作：去除首尾空白字符，如果指定了最大长度，
        则将字符串截断到该长度。如果输入为空或 None，返回空字符串。

        Args:
            text: 要清理的原始字符串。
            max_length: 最大长度限制，默认为 None 表示不限制长度。
                        如果字符串超过该长度，会截断到指定长度。

        Returns:
            str: 清理后的字符串。

        Example:
            >>> CommonHelper.sanitize_string("  Hello World  ")
            'Hello World'
            >>> CommonHelper.sanitize_string("Hello World", max_length=5)
            'Hello'
            >>> CommonHelper.sanitize_string(None)
            ''
        """
        if not text:
            return ""
        text = text.strip()
        if max_length and len(text) > max_length:
            text = text[:max_length]
        return text
