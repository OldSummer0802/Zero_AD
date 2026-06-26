#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自定义业务异常类模块

定义应用程序中使用的各种自定义异常类，用于在业务逻辑中抛出特定类型的错误，
便于统一的异常处理和错误响应。

异常类继承关系：
- BaseException（基础异常类）
  ├── ValidationException（参数校验异常）
  ├── FileUploadException（文件上传异常）
  ├── DetectionException（检测异常）
  ├── StorageException（存储异常）
  └── ModelException（模型异常）

每个异常类都包含以下属性：
- message: 错误消息，描述异常信息
- code: HTTP 状态码，对应异常类型
"""


class BaseException(Exception):
    """
    基础异常类，所有自定义业务异常的基类。

    继承自 Python 内置的 Exception 类，扩展了错误消息和状态码属性。
    所有业务相关的自定义异常都应继承此类，以便统一捕获和处理。

    属性：
        message (str): 错误消息，描述异常的具体信息。
        code (int): HTTP 状态码，表示异常类型，默认 500（服务器内部错误）。
    """

    def __init__(self, message: str = "系统异常", code: int = 500):
        """
        初始化基础异常类。

        Args:
            message: 错误消息，描述异常信息。默认为 "系统异常"。
            code: HTTP 状态码，对应异常类型。默认为 500。
        """
        self.message = message
        """
        错误消息属性，存储异常的描述信息。
        """
        self.code = code
        """
        HTTP 状态码属性，存储异常对应的 HTTP 状态码。
        """
        super().__init__(self.message)
        """
        调用父类 Exception 的构造方法，传入错误消息。
        这样可以保持 Python 标准异常的行为，
        例如 str(exception) 会返回错误消息。
        """


class ValidationException(BaseException):
    """
    参数校验异常类。

    当请求参数不合法、缺失或格式错误时抛出此异常。
    例如：缺少必要参数、参数类型不匹配、参数值超出范围等。

    对应的 HTTP 状态码为 400（Bad Request），表示客户端请求错误。

    属性：
        message (str): 错误消息，默认为 "参数校验失败"。
        code (int): HTTP 状态码，固定为 400。
    """

    def __init__(self, message: str = "参数校验失败"):
        """
        初始化参数校验异常。

        Args:
            message: 错误消息，描述参数校验失败的具体原因。
                     默认为 "参数校验失败"。
        """
        super().__init__(message, 400)


class FileUploadException(BaseException):
    """
    文件上传异常类。

    当文件上传过程中出现错误时抛出此异常。
    例如：文件过大、文件格式不支持、上传失败、文件损坏等。

    对应的 HTTP 状态码为 400（Bad Request），表示客户端请求错误。

    属性：
        message (str): 错误消息，默认为 "文件上传失败"。
        code (int): HTTP 状态码，固定为 400。
    """

    def __init__(self, message: str = "文件上传失败"):
        """
        初始化文件上传异常。

        Args:
            message: 错误消息，描述文件上传失败的具体原因。
                     默认为 "文件上传失败"。
        """
        super().__init__(message, 400)


class DetectionException(BaseException):
    """
    检测异常类。

    当执行检测任务过程中出现错误时抛出此异常。
    例如：检测模型加载失败、检测过程出错、结果处理异常等。

    对应的 HTTP 状态码为 500（Internal Server Error），表示服务器内部错误。

    属性：
        message (str): 错误消息，默认为 "检测失败"。
        code (int): HTTP 状态码，固定为 500。
    """

    def __init__(self, message: str = "检测失败"):
        """
        初始化检测异常。

        Args:
            message: 错误消息，描述检测失败的具体原因。
                     默认为 "检测失败"。
        """
        super().__init__(message, 500)


class StorageException(BaseException):
    """
    存储操作异常类。

    当文件存储相关操作失败时抛出此异常。
    例如：文件写入失败、目录创建失败、文件删除失败、磁盘空间不足等。

    对应的 HTTP 状态码为 500（Internal Server Error），表示服务器内部错误。

    属性：
        message (str): 错误消息，默认为 "存储操作失败"。
        code (int): HTTP 状态码，固定为 500。
    """

    def __init__(self, message: str = "存储操作失败"):
        """
        初始化存储异常。

        Args:
            message: 错误消息，描述存储操作失败的具体原因。
                     默认为 "存储操作失败"。
        """
        super().__init__(message, 500)


class ModelException(BaseException):
    """
    模型调用异常类。

    当调用 AI 模型服务失败时抛出此异常。
    例如：模型服务不可用、请求超时、返回结果格式错误、模型内部错误等。

    对应的 HTTP 状态码为 500（Internal Server Error），表示服务器内部错误。

    属性：
        message (str): 错误消息，默认为 "模型调用失败"。
        code (int): HTTP 状态码，固定为 500。
    """

    def __init__(self, message: str = "模型调用失败"):
        """
        初始化模型异常。

        Args:
            message: 错误消息，描述模型调用失败的具体原因。
                     默认为 "模型调用失败"。
        """
        super().__init__(message, 500)
