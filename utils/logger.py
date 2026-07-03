#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日志初始化工具模块

本模块提供日志系统的初始化和管理功能，采用 Python 标准库 logging 实现。

设计思路：
1. 采用单例模式思想：通过 logging.getLogger(name) 获取命名日志记录器，
   相同名称的 logger 在全局范围内唯一，避免重复创建。
2. 双通道输出：同时输出到控制台（stdout）和文件，便于开发调试和生产环境排查。
3. 按时间命名日志文件：每次启动程序生成一个带时间戳的日志文件，
   便于按时间追溯问题，格式为 YYYY-MM-DD_HH-MM-SS.log。
4. 可配置化：支持自定义日志级别、格式、日期格式、日志目录等参数，
   同时提供合理的默认值，开箱即用。
5. 安全性：每次 setup 前清空已有处理器，防止重复添加导致日志重复输出。

使用示例：
    from utils.logger import LoggerHelper
    
    # 初始化日志系统（在应用启动时调用一次）
    logger = LoggerHelper.setup_logger(name="myapp", level="DEBUG")
    
    # 在其他模块中获取日志记录器
    logger = LoggerHelper.get_logger("myapp")
    logger.info("这是一条信息日志")
"""

import logging
import sys
from datetime import datetime
from typing import Optional


class LoggerHelper:
    """日志工具类

    提供日志记录器的初始化和获取功能，封装了 logging 模块的常用配置。
    所有方法均为静态方法，可直接通过类名调用，无需实例化。
    """

    @staticmethod
    def setup_logger(
        name: str = "app",
        log_dir: str = "logs",
        level: str = "INFO",
        format_str: Optional[str] = None,
        date_format: Optional[str] = None,
    ) -> logging.Logger:
        """设置并初始化日志记录器

        配置日志记录器的输出渠道、格式和级别。会同时创建控制台处理器和文件处理器，
        并确保日志目录存在。如果指定名称的 logger 已存在，会先清除其所有处理器，
        避免重复添加。

        Args:
            name: 日志记录器的名称，用于区分不同模块的日志，默认为 "app"。
                  相同名称的 logger 在全局范围内共享同一实例。
            log_dir: 日志文件存放目录，默认为 "logs"。如果目录不存在会自动创建。
            level: 日志级别字符串，支持 "DEBUG"、"INFO"、"WARNING"、"ERROR"、
                   "CRITICAL"，不区分大小写，默认为 "INFO"。
            format_str: 日志格式字符串，使用 logging 模块的格式占位符。
                        默认为 "%(asctime)s [%(levelname)s] %(name)s: %(message)s"，
                        即：时间 [级别] 记录器名称: 消息内容。
            date_format: 日期时间格式字符串，使用 strftime 格式。
                         默认为 "%Y-%m-%d %H:%M:%S"，即：年-月-日 时:分:秒。

        Returns:
            logging.Logger: 配置完成的日志记录器实例，可直接用于输出日志。

        Raises:
            AttributeError: 当 level 参数指定的日志级别不存在时。
            OSError: 当日志目录创建失败或日志文件无法写入时。

        Example:
            >>> logger = LoggerHelper.setup_logger("myapp", "logs", "DEBUG")
            >>> logger.info("应用启动成功")
        """
        # 确保日志目录存在
        import os

        os.makedirs(log_dir, exist_ok=True)

        # 生成日志文件名：使用当前时间戳，精确到秒，避免文件名冲突
        log_filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".log"
        log_path = os.path.join(log_dir, log_filename)

        # 设置默认格式
        if format_str is None:
            # 默认日志格式：时间 [级别] 模块名.函数名: 消息内容
            format_str = "%(asctime)s [%(levelname)s] %(module)s.%(funcName)s: %(message)s"
        if date_format is None:
            # 默认日期格式：年-月-日 时:分:秒
            date_format = "%Y-%m-%d %H:%M:%S"

        # 获取或创建 logger（同名 logger 全局唯一）
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level.upper()))

        # 清除已有的处理器（避免重复添加导致日志重复输出）
        logger.handlers.clear()

        # 创建格式化器，统一控制台和文件的输出格式
        formatter = logging.Formatter(format_str, date_format)

        # 控制台处理器：将日志输出到标准输出流
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(getattr(logging, level.upper()))
        sh.setFormatter(formatter)
        logger.addHandler(sh)

        # 文件处理器：将日志写入文件，使用 UTF-8 编码避免中文乱码
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(getattr(logging, level.upper()))
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        logger.info(f"日志初始化完成，日志文件: {log_path}")

        return logger

    @staticmethod
    def get_logger(name: str = "app") -> logging.Logger:
        """获取已存在的日志记录器

        根据名称获取对应的日志记录器实例。如果指定名称的 logger 尚未初始化，
        会返回一个默认配置的 logger（但不建议在未 setup 前使用）。

        Args:
            name: 日志记录器的名称，应与 setup_logger 时使用的名称一致，
                  默认为 "app"。

        Returns:
            logging.Logger: 对应名称的日志记录器实例。

        Note:
            建议在应用启动时先调用 setup_logger 进行初始化，
            之后在各模块中通过 get_logger 获取使用。

        Example:
            >>> logger = LoggerHelper.get_logger("myapp")
            >>> logger.debug("调试信息")
        """
        return logging.getLogger(name)
