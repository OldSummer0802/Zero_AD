#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用工具包（utils package）

本包封装了项目中常用的工具类和函数，按功能划分为多个模块，
通过 __init__.py 统一导出，便于外部调用。

包含的工具模块：
- file_helper: 文件处理工具类（FileHelper），提供目录管理、路径安全、
               文件上传保存、图片文件扫描等文件相关操作。
- logger: 日志工具类（LoggerHelper），提供日志系统的初始化和管理功能，
          支持控制台和文件双通道输出。
- common: 通用工具类（CommonHelper），提供时间处理、随机数生成、
          数据校验、字符串清理等通用功能。

使用方式：
    # 直接从 utils 包导入（推荐）
    from utils import FileHelper, LoggerHelper, CommonHelper
    
    # 也可以从子模块导入
    from utils.file_helper import FileHelper
"""

# 从各子模块导入工具类，统一在包级别暴露
from .file_helper import FileHelper
from .logger import LoggerHelper
from .common import CommonHelper

# __all__ 列表定义了使用 `from utils import *` 时会导出的内容
# 同时也作为包的公开 API 文档
__all__ = [
    "FileHelper",      # 文件处理工具类
    "LoggerHelper",    # 日志工具类
    "CommonHelper",    # 通用工具类
]
