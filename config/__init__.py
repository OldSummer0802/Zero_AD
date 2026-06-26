#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置包模块

作为配置包的入口模块，统一导出配置相关的类和函数，
简化外部模块的导入方式。外部模块只需从 config 包导入，
无需关心内部的模块结构。

导出的内容包括：
- BaseConfig: 配置基类，定义所有配置项的接口规范
- get_config: 获取配置实例的函数，根据环境名称返回对应配置
- DevelopmentConfig: 开发环境配置类
- ProductionConfig: 生产环境配置类

使用方式：
    from config import get_config, BaseConfig
    config = get_config("development")
"""

from .base import BaseConfig
from .settings import get_config, DevelopmentConfig, ProductionConfig

__all__ = [
    "BaseConfig",
    "get_config",
    "DevelopmentConfig",
    "ProductionConfig",
]
"""
模块公开接口列表。

定义了本模块对外暴露的公共 API，使用 `from config import *` 时
只会导入此列表中的名称。列表包含：
- BaseConfig: 配置基类
- get_config: 获取配置实例的函数
- DevelopmentConfig: 开发环境配置类
- ProductionConfig: 生产环境配置类
"""
