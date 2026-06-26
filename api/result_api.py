#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测结果查询接口业务逻辑模块

本模块负责提供检测结果的查询功能，包括：
    - 批量查询：根据时间戳获取整个检测批次的结果列表
    - 详情查询：根据时间戳和结果ID获取单张图片的详细检测信息

主要功能特点：
    - 支持图片路径的URL转换，便于前端直接访问
    - 异常图片返回标注后的结果图，正常图片返回原图
    - 结果数据从RecordStore缓存中读取，提升查询速度
"""

import os
import json
from flask import request, jsonify
from datetime import datetime

from core import error_response, success_response
from utils import LoggerHelper
from storage import RecordStore


class ResultAPI:
    """检测结果查询API类

    本类负责处理检测结果相关的查询请求，提供结果列表和详情查询功能。

    主要职责：
        - 根据时间戳查询检测批次的完整结果列表
        - 根据时间戳和结果ID查询单张图片的详细检测信息
        - 将本地文件路径转换为可访问的URL路径供前端使用
        - 处理查询异常，返回友好的错误信息

    Attributes:
        config: 系统配置对象，包含上传目录路径等配置
        logger: 日志记录器对象，用于记录查询日志
        storage: RecordStore存储对象，用于读取缓存的检测结果
    """

    def __init__(self, config, logger, storage: RecordStore):
        """初始化结果查询API实例

        Args:
            config: 配置对象，包含系统运行所需的各项配置参数
            logger: 日志记录器，用于记录接口运行过程中的各类日志
            storage: 存储对象，用于读取缓存的检测结果数据

        Returns:
            None

        Raises:
            无显式异常抛出
        """
        self.config = config
        self.logger = logger
        self.storage = storage

    def get_results(self):
        """获取检测结果列表

        根据时间戳查询指定检测批次的所有检测结果。
        自动将图片路径转换为可通过HTTP访问的URL路径。

        请求参数（query参数）：
            timestamp: 检测批次时间戳，用于定位具体的检测结果

        返回数据：
            list: 检测结果列表，每个元素包含：
                - id: 结果序号
                - filename: 文件名
                - status: 检测状态（"正常"/"异常"）
                - confidence: 置信度
                - description: 故障描述
                - bboxes: 边界框列表
                - imagePath: 图片访问URL（异常图片返回标注图，正常返回原图）
                - 其他检测结果字段

        Returns:
            flask.Response: JSON格式的响应对象，包含检测结果列表

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        try:
            # 从URL参数中获取时间戳
            timestamp = request.args.get("timestamp", "")
            # 从存储中获取该批次的检测结果
            result_data = self.storage.get(timestamp, [])

            # 处理图片路径，转换为前端可访问的URL
            for result in result_data:
                # 异常图片使用标注后的结果图
                if result["status"] == "异常" and result.get("result_image_path"):
                    rel_path = os.path.relpath(
                        result["result_image_path"], self.config.UPLOADS_DIR
                    )
                    result["imagePath"] = f"/uploads/{rel_path}"
                # 正常图片或无结果图时使用原图
                else:
                    result["imagePath"] = (
                        f"/uploads/{timestamp}/aim_detect/{result['filename']}"
                    )

            return jsonify(success_response(data=result_data, message="获取成功"))

        except Exception as e:
            self.logger.error(f"获取检测结果异常: {str(e)}")
            return error_response("获取失败", str(e))

    def get_detail(self, timestamp: str, result_id: int):
        """获取单条检测结果详情

        根据时间戳和结果ID，查询单张图片的详细检测信息。
        若未找到对应结果，返回带有提示信息的默认数据。

        Args:
            timestamp: 检测批次时间戳，用于定位检测批次
            result_id: 结果ID，用于定位具体的某条检测结果

        请求参数（URL路径参数）：
            timestamp: 时间戳
            result_id: 结果ID

        返回数据：
            dict: 检测结果详情，包含：
                - id: 结果序号
                - fileName: 文件名
                - status: 检测状态
                - confidence: 置信度
                - description: 故障描述
                - detectTime: 检测时间
                - imagePath: 图片访问URL
                - 其他检测结果字段

        Returns:
            flask.Response: JSON格式的响应对象，包含检测结果详情

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        try:
            # 从存储中获取该批次的所有结果
            result_list = self.storage.get(timestamp, [])
            # 根据ID查找对应的结果详情
            detail_data = next(
                (item for item in result_list if item["id"] == result_id), None
            )

            # 未找到对应结果时，返回默认提示数据
            if not detail_data:
                self.logger.warning(
                    f"未找到检测记录：timestamp={timestamp}, id={result_id}, 总记录数={len(result_list)}"
                )
                detail_data = {
                    "id": result_id,
                    "fileName": "未知文件",
                    "status": "未知",
                    "confidence": 0.0,
                    "description": "未找到对应检测结果",
                    "detectTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "imagePath": "",
                }
            else:
                # 填充检测时间字段
                detail_data["detectTime"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                # 处理图片路径，转换为前端可访问的URL
                if detail_data["status"] == "异常" and detail_data.get(
                    "result_image_path"
                ):
                    rel_path = os.path.relpath(
                        detail_data["result_image_path"], self.config.UPLOADS_DIR
                    )
                    detail_data["imagePath"] = f"/uploads/{rel_path}"
                else:
                    detail_data["imagePath"] = (
                        f"/uploads/{timestamp}/aim_detect/{detail_data['filename']}"
                    )

            return jsonify(success_response(data=detail_data, message="获取成功"))

        except Exception as e:
            self.logger.error(f"获取检测详情异常: {str(e)}")
            return error_response("获取失败", str(e))
