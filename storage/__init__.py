#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
存储层模块

本模块是Zero AD系统的数据持久化与内存存储核心，采用分层架构设计：

整体架构：
    - BaseStore：存储抽象基类，定义统一的存储接口规范
    - RecordStore：内存存储实现，基于字典的轻量级键值存储，用于临时数据缓存
    - DatabaseManager：SQLite数据库管理器，负责持久化存储检测记录、故障库、漏报库、误报库等核心数据

职责划分：
    1. 内存存储（RecordStore）：
       - 用于运行时临时数据缓存
       - 提供快速读写访问
       - 生命周期与进程一致，程序退出数据丢失

    2. 持久化存储（DatabaseManager）：
       - 基于SQLite的关系型数据库
       - 存储检测动作记录、检测结果、故障样本库、漏报样本库、误报样本库
       - 存储笑话/典故等内容数据
       - 数据持久化保存，支持历史回溯
"""

from .base_store import BaseStore
from .record_store import RecordStore
from .database import DatabaseManager

__all__ = [
    "BaseStore",        # 存储抽象基类，定义统一的存储接口规范
    "RecordStore",      # 内存存储实现，基于字典的轻量级键值存储
    "DatabaseManager",  # SQLite数据库管理器，负责持久化数据存储
]
