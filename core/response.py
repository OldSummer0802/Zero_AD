#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一接口响应格式模块

定义应用程序统一的 API 响应格式和构建工具，确保所有接口返回的数据结构一致，
便于前端统一处理。

主要功能：
- 提供 ResponseBuilder 类，包含构建成功响应、错误响应、通用 JSON 响应的静态方法
- 提供 success_response 快捷函数，快速构建成功响应
- 提供 error_response 快捷函数，快速构建错误响应

响应格式规范：
- 成功响应：{"success": true, "message": "...", "data": ...}
- 失败响应：{"success": false, "message": "...", "error": "..."}
"""

from typing import Any, Dict, Optional
from flask import jsonify


class ResponseBuilder:
    """
    统一响应构建器类。

    提供一系列静态方法，用于构建标准化的 API 响应。
    所有接口的响应都应通过此类构建，确保响应格式的一致性。

    响应数据结构说明：
    - success (bool): 请求是否成功
    - message (str): 响应消息，用于描述操作结果
    - data (Any, 可选): 响应数据，成功时返回的业务数据
    - error (str, 可选): 错误详情，失败时返回的详细错误信息
    """

    @staticmethod
    def success(data: Any = None, message: str = "操作成功") -> Dict[str, Any]:
        """
        构建成功响应。

        创建一个表示操作成功的响应字典，包含成功标识、消息和可选数据。

        Args:
            data: 响应数据，可以是任意类型（字典、列表、字符串等）。
                  默认为 None，为 None 时不包含 data 字段。
            message: 响应消息，描述操作成功的具体内容。
                     默认为 "操作成功"。

        Returns:
            Dict[str, Any]: 成功响应字典，结构为：
                {
                    "success": True,
                    "message": "...",
                    "data": ...  # 可选，仅当 data 不为 None 时存在
                }

        Example:
            >>> ResponseBuilder.success({"id": 1, "name": "test"})
            {'success': True, 'message': '操作成功', 'data': {'id': 1, 'name': 'test'}}
            >>> ResponseBuilder.success(message="创建成功")
            {'success': True, 'message': '创建成功'}
        """
        result = {
            "success": True,
            "message": message,
        }
        """
        基础响应字典，包含成功标识和消息。
        """
        if data is not None:
            result["data"] = data
        """
        如果提供了数据，则添加到响应字典中。
        为 None 时不添加，保持响应简洁。
        """
        return result

    @staticmethod
    def error(
        message: str = "操作失败",
        error: Optional[str] = None,
        status_code: int = 500,
    ) -> tuple:
        """
        构建错误响应。

        创建一个表示操作失败的响应，包含失败标识、错误消息、
        可选的错误详情和 HTTP 状态码。

        Args:
            message: 错误消息，简要描述错误类型。
                     默认为 "操作失败"。
            error: 错误详情，提供更详细的错误信息，便于调试。
                   默认为 None，为 None 时不包含 error 字段。
            status_code: HTTP 状态码，用于表示错误类型。
                         默认为 500（服务器内部错误）。

        Returns:
            tuple: (响应对象, 状态码) 元组，可直接作为 Flask 视图函数的返回值。
                   响应对象是 Flask 的 Response 对象，内容为 JSON 格式。

        Example:
            >>> ResponseBuilder.error("参数错误", "id 不能为空", 400)
            (<Response 400 BAD REQUEST>, 400)
        """
        result = {
            "success": False,
            "message": message,
        }
        """
        基础响应字典，包含失败标识和错误消息。
        """
        if error is not None:
            result["error"] = error
        """
        如果提供了错误详情，则添加到响应字典中。
        为 None 时不添加，避免暴露过多信息。
        """
        return jsonify(result), status_code

    @staticmethod
    def json_response(
        success: bool,
        message: str,
        data: Any = None,
        error: Optional[str] = None,
        status_code: int = 200,
    ) -> tuple:
        """
        构建通用 JSON 响应。

        这是一个通用的响应构建方法，可以构建成功或失败的响应，
        灵活控制响应的各个字段。

        Args:
            success: 请求是否成功，True 表示成功，False 表示失败。
            message: 响应消息，描述操作结果。
            data: 响应数据，成功时返回的业务数据。
                  默认为 None，为 None 时不包含 data 字段。
            error: 错误详情，失败时返回的详细错误信息。
                   默认为 None，为 None 时不包含 error 字段。
            status_code: HTTP 状态码。
                         默认为 200（成功）。

        Returns:
            tuple: (响应对象, 状态码) 元组，可直接作为 Flask 视图函数的返回值。
                   响应对象是 Flask 的 Response 对象，内容为 JSON 格式。

        Example:
            >>> ResponseBuilder.json_response(True, "获取成功", {"items": []})
            (<Response 200 OK>, 200)
            >>> ResponseBuilder.json_response(False, "未找到", None, "资源不存在", 404)
            (<Response 404 NOT FOUND>, 404)
        """
        result = {
            "success": success,
            "message": message,
        }
        """
        基础响应字典，包含成功标识和消息。
        """
        if data is not None:
            result["data"] = data
        """
        如果提供了数据，则添加到响应字典中。
        """
        if error is not None:
            result["error"] = error
        """
        如果提供了错误详情，则添加到响应字典中。
        """
        return jsonify(result), status_code


def success_response(data: Any = None, message: str = "操作成功") -> Dict[str, Any]:
    """
    成功响应快捷函数。

    对 ResponseBuilder.success 的封装，提供更简洁的调用方式。
    用于快速构建成功响应字典。

    Args:
        data: 响应数据，可以是任意类型。默认为 None。
        message: 响应消息。默认为 "操作成功"。

    Returns:
        Dict[str, Any]: 成功响应字典，结构同 ResponseBuilder.success。

    Example:
        >>> success_response({"result": "ok"})
        {'success': True, 'message': '操作成功', 'data': {'result': 'ok'}}
    """
    return ResponseBuilder.success(data, message)


def error_response(
    message: str = "操作失败",
    error: Optional[str] = None,
    status_code: int = 500,
) -> tuple:
    """
    错误响应快捷函数。

    对 ResponseBuilder.error 的封装，提供更简洁的调用方式。
    用于快速构建错误响应。

    Args:
        message: 错误消息。默认为 "操作失败"。
        error: 错误详情。默认为 None。
        status_code: HTTP 状态码。默认为 500。

    Returns:
        tuple: (响应对象, 状态码) 元组，同 ResponseBuilder.error。

    Example:
        >>> error_response("无效请求", "参数格式错误", 400)
        (<Response 400 BAD REQUEST>, 400)
    """
    return ResponseBuilder.error(message, error, status_code)
