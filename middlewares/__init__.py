#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中间件包（middlewares package）

本包封装了项目中使用的各类中间件，用于在请求处理流程中添加横切关注点功能，
如日志记录、认证鉴权、性能监控等。

中间件采用装饰器模式实现，可灵活应用于单个视图函数或通过蓝图批量应用，
不会侵入业务逻辑代码。

包含的中间件模块：
- request_log: 请求日志中间件（request_log_middleware），
               自动记录 HTTP 请求的开始、完成、异常信息及处理耗时。

使用方式：
    # 直接从 middlewares 包导入（推荐）
    from middlewares import request_log_middleware
    
    # 也可以从子模块导入
    from middlewares.request_log import request_log_middleware
"""

# 从子模块导入中间件，统一在包级别暴露
from .request_log import request_log_middleware

# __all__ 列表定义了使用 `from middlewares import *` 时会导出的内容
# 同时也作为包的公开 API 文档
__all__ = [
    "request_log_middleware",    # 请求日志中间件
]
