#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心抽象层包模块

作为 core 包的入口模块，统一导出核心功能相关的类和函数，
包括响应构建器、自定义异常类以及基础模型等。

该模块是应用程序的核心基础设施，提供以下能力：
- 统一的 API 响应格式构建工具
- 丰富的自定义业务异常类
- 基础模型基类

导出内容分类：
1. 响应构建相关：
   - ResponseBuilder: 统一响应构建器类
   - success_response: 成功响应快捷函数
   - error_response: 错误响应快捷函数

2. 异常类相关：
   - BaseException: 基础异常类
   - ValidationException: 参数校验异常
   - FileUploadException: 文件上传异常
   - DetectionException: 检测异常
   - StorageException: 存储异常
   - ModelException: 模型异常

3. 模型基类相关：
   - BaseModel: 基础模型基类
"""

from .response import ResponseBuilder, success_response, error_response
from .exceptions import (
    BaseException,
    ValidationException,
    FileUploadException,
    DetectionException,
    StorageException,
    ModelException,
)
from .base_model import BaseModel

__all__ = [
    "ResponseBuilder",
    "success_response",
    "error_response",
    "BaseException",
    "ValidationException",
    "FileUploadException",
    "DetectionException",
    "StorageException",
    "ModelException",
    "BaseModel",
]
"""
模块公开接口列表。

定义了本模块对外暴露的公共 API，使用 `from core import *` 时
只会导入此列表中的名称。列表包含三类内容：

响应构建工具：
- ResponseBuilder: 统一响应构建器类
- success_response: 成功响应快捷函数
- error_response: 错误响应快捷函数

自定义异常类：
- BaseException: 基础异常类
- ValidationException: 参数校验异常
- FileUploadException: 文件上传异常
- DetectionException: 检测异常
- StorageException: 存储异常
- ModelException: 模型异常

模型基类：
- BaseModel: 基础模型基类
"""
