#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
请求日志中间件模块

本模块提供 Flask 请求日志中间件，用于自动记录 HTTP 请求的开始、结束和异常信息，
包括请求方法、路径、客户端 IP、User-Agent、耗时、状态码等关键信息。

设计思路：
1. 装饰器模式：以装饰器形式实现，可灵活应用于单个视图函数或通过蓝图批量应用。
2. 非侵入式：使用 Flask 的 g 对象存储请求开始时间，不修改原函数的业务逻辑。
3. 完整的生命周期记录：记录请求开始、正常完成、异常抛出三种状态。
4. 性能监控：自动计算请求处理耗时，便于性能分析和慢查询定位。
5. 可配置：支持传入自定义的 logger 实例，灵活对接不同的日志系统。

使用示例：
    from flask import Flask
    from middlewares.request_log import request_log_middleware
    from utils.logger import LoggerHelper
    
    app = Flask(__name__)
    logger = LoggerHelper.setup_logger()
    
    # 应用于单个视图函数
    @app.route("/api/test")
    @request_log_middleware(logger)
    def test():
        return "ok"
"""

import time
from flask import request, g
from functools import wraps
from typing import Callable


def request_log_middleware(logger=None):
    """请求日志中间件装饰器工厂函数

    创建一个请求日志装饰器，用于自动记录 HTTP 请求的详细信息。
    支持自定义日志记录器，可灵活对接不同的日志系统。

    记录的信息包括：
    - 请求开始：HTTP 方法、请求路径、客户端 IP、User-Agent
    - 请求完成：HTTP 方法、请求路径、处理耗时、响应状态码
    - 请求异常：HTTP 方法、请求路径、处理耗时、异常信息

    Args:
        logger: 日志记录器实例，可选。如果为 None，则不输出日志。
                建议传入 logging.Logger 或 LoggerHelper 的实例。

    Returns:
        Callable: 返回一个装饰器函数，该装饰器可应用于 Flask 视图函数。

    Example:
        >>> logger = LoggerHelper.get_logger()
        >>> @app.route("/api/test")
        ... @request_log_middleware(logger)
        ... def test():
        ...     return "ok"
    """

    def decorator(f: Callable) -> Callable:
        """装饰器函数，用于包装视图函数

        Args:
            f: 被装饰的视图函数。

        Returns:
            Callable: 包装后的函数，具有请求日志记录功能。
        """
        @wraps(f)
        def wrapped(*args, **kwargs):
            """包装函数，在原函数执行前后记录请求日志

            Args:
                *args: 传递给原函数的位置参数。
                **kwargs: 传递给原函数的关键字参数。

            Returns:
                原函数的返回值，通常是 Flask 响应对象。

            Raises:
                Exception: 原函数抛出的任何异常都会被重新抛出，
                           但在抛出前会记录错误日志。
            """
            # 记录请求开始时间，存储在 Flask 的 g 对象中，便于后续计算耗时
            g.start_time = time.time()

            # 记录请求开始信息
            if logger:
                logger.info(
                    f"请求开始 - 方法: {request.method}, 路径: {request.path}, "
                    f"IP: {request.remote_addr}, User-Agent: {request.user_agent}"
                )

            try:
                # 执行原视图函数
                response = f(*args, **kwargs)

                # 计算请求处理耗时（秒）
                elapsed_time = time.time() - g.start_time

                # 记录请求完成信息
                if logger:
                    logger.info(
                        f"请求完成 - 方法: {request.method}, 路径: {request.path}, "
                        f"耗时: {elapsed_time:.3f}s, 状态码: {getattr(response, 'status_code', 200)}"
                    )

                return response

            except Exception as e:
                # 计算请求处理耗时（秒）
                elapsed_time = time.time() - g.start_time

                # 记录请求异常信息
                if logger:
                    logger.error(
                        f"请求异常 - 方法: {request.method}, 路径: {request.path}, "
                        f"耗时: {elapsed_time:.3f}s, 错误: {str(e)}"
                    )

                # 重新抛出异常，让上层的异常处理机制继续处理
                raise

        return wrapped

    return decorator
