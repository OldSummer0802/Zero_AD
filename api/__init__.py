#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API层模块 - Zero_AD故障检测系统接口层

本模块是系统的API接口层，负责处理HTTP请求、参数校验、业务逻辑调度和响应返回。
整体架构采用分层设计：
    - API层（本模块）：接收HTTP请求，进行参数校验，调用业务逻辑层
    - Service层：核心业务逻辑实现（检测服务、内容服务等）
    - Storage层：数据持久化（数据库、文件存储等）
    - Core层：通用核心组件（异常定义、响应封装等）
    - Utils层：工具类函数集合

主要功能模块：
    1. DetectAPI - 故障检测接口（文件上传、检测执行、结果保存）
    2. ResultAPI - 检测结果查询接口（结果列表、详情查看）
    3. ReviewAPI - 复核入库接口（确认入库、漏报入库、误报入库）
    4. ChatAPI - 智能体对话接口（AI对话、分析报告生成，当前为Mock实现）
"""

from .detect_api import DetectAPI
from .chat_api import ChatAPI
from .result_api import ResultAPI
from .review_api import ReviewAPI

__all__ = [
    "DetectAPI",    # 故障检测API类：负责文件上传、调用检测服务、保存检测结果
    "ChatAPI",      # 智能体对话API类：负责AI对话交互、分析报告生成（当前为Mock实现）
    "ResultAPI",    # 结果查询API类：负责检测结果列表查询和详情查看
    "ReviewAPI",    # 复核入库API类：负责确认入库、漏报入库、误报入库等复核业务
]
