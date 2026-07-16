#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
故障检测接口业务逻辑模块

本模块实现了Zero_AD系统-普通模式的核心故障检测功能API，负责处理用户的故障检测请求。
检测流程概述：
    1. 接收用户上传的待检测图片和正样本图片/异常故障形态描述文本
    2. 在uploads文件夹下创建按时间戳命名的目录结构存储上传文件
    3. 校验输入参数（待检测样本不能为空，正样本和描述不能同时为空）
    4. 调用检测服务执行故障检测（支持PatchCore和Grounding两种检测方式）
    5. 将检测结果保存到存储系统和数据库
    6. 记录批次检测统计信息

检测方式说明：
    - PatchCore：基于正样本的无监督异常检测，需要提供正样本图片
    - Grounding：基于文本描述的零样本检测，需要提供故障形态描述
    - 混合模式：同时提供正样本和描述时，两种方式结合使用
"""

import os
import json
import traceback
import threading
import time
from flask import request, jsonify
from datetime import datetime

from core import (
    ValidationException,
    DetectionException,
    error_response,
    success_response,
)
from utils import FileHelper, CommonHelper, LoggerHelper
from storage import RecordStore, DatabaseManager
from service.detection_service import DetectionService
from service.content_service import ContentService


class DetectAPI:
    """故障检测API类

    本类负责处理故障检测相关的HTTP请求，是系统核心功能的入口。

    主要职责：
        - 接收并处理用户的检测请求
        - 管理上传文件的存储（按时间戳目录组织）
        - 调用检测服务执行实际的故障检测
        - 持久化检测结果（文件存储 + 数据库存储）
        - 记录检测批次的统计信息

    检测流程：
        1. 参数解析与校验
        2. 创建时间戳目录结构
        3. 保存上传的正样本和待检测文件
        4. 调用DetectionService执行检测
        5. 保存检测结果到存储和数据库
        6. 记录批次统计信息
        7. 返回检测完成响应

    Attributes:
        config: 系统配置对象，包含上传目录、等待内容间隔等配置
        logger: 日志记录器对象，用于记录运行日志
        storage: RecordStore存储对象，用于缓存检测结果
        db: DatabaseManager数据库管理器对象，用于数据库操作
        detection_service: DetectionService检测服务对象，执行实际检测逻辑
        content_service: ContentService内容服务对象，提供等待时的趣味内容
    """

    def __init__(self, config, logger, storage: RecordStore):
        """初始化检测API实例

        Args:
            config: 配置对象，包含系统运行所需的各项配置参数
            logger: 日志记录器，用于记录接口运行过程中的各类日志
            storage: 存储对象，用于缓存检测结果数据，提供快速读取能力

        Returns:
            None

        Raises:
            无显式异常抛出，依赖注入的对象初始化异常会向上传播
        """
        self.config = config
        self.logger = logger
        self.storage = storage
        self.db = DatabaseManager()
        self.detection_service = DetectionService(config, logger)
        self.content_service = ContentService(self.db, config, logger)

    # 普通模式 故障检测入口
    def detect(self):
        """执行故障检测主接口

        接收用户的检测请求，处理文件上传，调用检测服务，保存检测结果。

        请求参数（form-data格式）：
            positiveSample: 正样本路径字符串（可选，与description至少填一个）
            detectSample: 待检测样本路径字符串（必填）
            description: 异常故障形态描述（可选，与positiveSample至少填一个）
            timestamp: 请求时间戳（可选，自动生成）
            positiveSampleFile: 正样本文件列表（多文件）
            detectSampleFile: 待检测样本文件列表（多文件）
            positiveSampleSingleFile: 正样本单文件
            detectSampleSingleFile: 待检测样本单文件

        返回数据：
            timestamp: 检测批次时间戳
            message: 检测完成提示信息

        Returns:
            flask.Response: JSON格式的响应对象，包含检测完成状态和时间戳

        Raises:
            ValidationException: 参数校验失败时抛出，返回400状态码
            Exception: 其他未知异常，返回500错误
        """
        try:
            self.logger.info("普通模式:检测接口：收到检测请求")

            # ========== 1. 参数解析 ==========
            positive_sample = request.form.get("positiveSample", "").strip()
            detect_sample = request.form.get("detectSample", "").strip()
            description = request.form.get("description", "").strip()
            timestamp = request.form.get("timestamp", CommonHelper.generate_timestamp())
            self.logger.info(
                f"普通模式:检测接口：参数 - positive_sample={positive_sample}, detect_sample={detect_sample}, description={description}, timestamp={timestamp}"
            )

            # ========== 2. 参数校验 ==========
            # 待检测样本路径不能为空
            if not detect_sample:
                self.logger.warning("普通模式:检测接口：待检测样本路径为空")
                raise ValidationException("普通模式:待检测样本路径不能为空")

            # 正样本路径和异常故障形态描述不能同时为空，至少需要一种检测依据
            if not positive_sample and not description:
                self.logger.warning(
                    "普通模式:检测接口：正样本路径和异常故障形态描述同时为空"
                )
                raise ValidationException(
                    "普通模式:正样本路径和异常故障形态描述不能同时为空"
                )

            # ========== 3. 创建目录结构 ==========
            # 按时间戳创建独立目录，每个检测批次隔离存储
            timestamp_dir = os.path.join(self.config.UPLOADS_DIR, timestamp)
            normal_dir = os.path.join(timestamp_dir, "normal")  # 正样本目录
            detect_dir = os.path.join(timestamp_dir, "aim_detect")  # 待检测样本目录

            self.logger.info(
                f"普通模式:检测接口：创建目录 - normal_dir={normal_dir}, detect_dir={detect_dir}"
            )

            # 确保目录存在，不存在则创建
            FileHelper.ensure_dir(normal_dir)
            FileHelper.ensure_dir(detect_dir)

            # ========== 4. 保存上传文件 ==========
            # 保存正样本文件（支持多文件上传）
            FileHelper.save_uploaded_files(
                request.files.getlist("positiveSampleFile"), normal_dir
            )
            # 保存待检测文件（支持多文件上传）
            FileHelper.save_uploaded_files(
                request.files.getlist("detectSampleFile"), detect_dir
            )
            # 保存正样本单文件（兼容单文件上传方式）
            FileHelper.save_uploaded_files(
                request.files.getlist("positiveSampleSingleFile"), normal_dir
            )
            # 保存待检测单文件（兼容单文件上传方式）
            FileHelper.save_uploaded_files(
                request.files.getlist("detectSampleSingleFile"), detect_dir
            )

            # 统计上传文件数量
            normal_count = (
                len(os.listdir(normal_dir)) if os.path.exists(normal_dir) else 0
            )
            detect_count = (
                len(os.listdir(detect_dir)) if os.path.exists(detect_dir) else 0
            )
            self.logger.info(
                f"普通模式:检测接口：文件上传完成 - 正样本={normal_count}张，待检测={detect_count}张"
            )

            # ========== 5. 执行故障检测 ==========
            self.logger.info("普通模式:检测接口：开始执行检测")
            detect_start_time = time.time()  # 记录检测开始时间
            result_list = self._perform_detection(detect_dir, normal_dir, description)
            detect_end_time = time.time()  # 记录检测结束时间
            detect_duration = detect_end_time - detect_start_time  # 计算检测耗时
            # 计算平均每张图片的检测耗时（秒/张）
            avg_detect_time = detect_duration / len(result_list) if result_list else 0

            # ========== 6. 保存检测结果 ==========
            self.logger.info("普通模式:检测接口：存储检测结果")
            # 保存到内存/文件存储（用于快速查询）
            self.storage.save(timestamp, result_list)
            # 逐条保存到数据库（用于持久化和复杂查询）
            for result in result_list:
                # 将处理日志序列化为JSON字符串存储
                process_log = (
                    json.dumps(result.get("process_log", []), ensure_ascii=False)
                    if result.get("process_log")
                    else ""
                )
                self.db.insert_result(
                    timestamp,
                    {
                        "file_name": result.get("filename", ""),
                        "status": result.get("status", "unknown"),
                        "confidence": result.get("confidence", 0.0),
                        "description": result.get("description", ""),
                        "bbox": (
                            json.dumps(result.get("bboxes", []), ensure_ascii=False)
                            if result.get("bboxes")
                            else ""
                        ),
                        "image_path": result.get("original_path", ""),
                        "result_image_path": result.get("result_image_path", ""),
                        "method": result.get("method", ""),
                        "process_log": process_log,
                    },
                )

            # ========== 7. 记录批次统计信息 ==========
            # 统计异常和正常图片数量
            abnormal_count = sum(1 for r in result_list if r["status"] == "异常")
            normal_count = len(result_list) - abnormal_count
            # 确定检测类型（根据输入自动判断）
            detect_type = ""
            if os.listdir(normal_dir):
                detect_type += "patchcore"
            if description:
                detect_type += "+grounding" if detect_type else "grounding"

            self.logger.info(
                f"普通模式:检测接口：保存批次记录到数据库 - 总数={len(result_list)}, 异常={abnormal_count}, 类型={detect_type}, 耗时={detect_duration:.2f}秒"
            )
            # 保存批次记录到数据库（包含检测耗时）
            self.db.insert_record(
                timestamp,
                {
                    "detect_type": detect_type,
                    "detect_duration": detect_duration,
                    "total_count": len(result_list),
                    "abnormal_count": abnormal_count,
                    "normal_count": normal_count,
                },
            )

            # 将平均检测耗时信息添加到结果数据中，供前端展示
            for result in result_list:
                result["avg_detect_time"] = avg_detect_time

            self.logger.info(
                f"普通模式:批次 {timestamp} 检测完成，共处理 {len(result_list)} 张图片，异常 {abnormal_count} 张"
            )

            # ========== 8. 返回响应 ==========
            return jsonify(
                success_response(data={"timestamp": timestamp}, message="检测完成")
            )

        except ValidationException as e:
            # 参数校验异常，返回400状态码
            self.logger.warning(f"普通模式:检测接口：参数校验失败 - {e.message}")
            return error_response("普通模式:" + e.message, status_code=400)
        except Exception as e:
            # 其他未知异常，记录完整堆栈信息
            self.logger.error(f"普通模式:检测接口异常: {traceback.format_exc()}")
            return error_response("普通模式:检测失败", str(e))

    # 普通模式检测逻辑
    def _perform_detection(
        self, detect_dir: str, normal_dir: str, description: str
    ) -> list:
        """执行检测逻辑（内部方法）

        根据提供的正样本目录和异常描述，调用检测服务执行故障检测。
        智能判断使用哪种检测方式：
            - 有正样本 + 有描述：混合检测（PatchCore + Grounding）
            - 有正样本 + 无描述：PatchCore检测
            - 无正样本 + 有描述：Grounding检测

        Args:
            detect_dir: 待检测图片所在的目录路径
            normal_dir: 正样本图片所在的目录路径
            description: 异常故障形态的文本描述

        Returns:
            list: 检测结果列表，每个元素是一个字典，包含以下字段：
                - id: 结果序号（从1开始）
                - filename: 文件名
                - status: 检测状态（"正常"/"异常"）
                - confidence: 置信度（0.0-1.0）
                - description: 故障描述
                - bboxes: 检测到的异常区域边界框列表
                - original_path: 原始图片路径
                - result_image_path: 标注后的结果图片路径
                - method: 使用的检测方法
                - process_log: 检测过程日志

        Raises:
            DetectionException: 检测服务执行失败时抛出
        """
        # 判断是否有正样本文件，决定是否使用PatchCore
        has_normal_files = len(os.listdir(normal_dir)) > 0
        normal_dir_to_use = normal_dir if has_normal_files else None

        self.logger.info(
            f"普通模式:检测执行：检测目录={detect_dir}, 正样本目录={normal_dir_to_use}, 描述={description}"
        )

        # 调用检测服务执行实际检测
        results = self.detection_service.detect(
            detect_dir=detect_dir,
            normal_dir=normal_dir_to_use,
            description=description,
        )

        # 为每条结果添加序号ID（从1开始）
        for idx, result in enumerate(results):
            result["id"] = idx + 1

        return results

    # 获取普通模式故障检测时前端显示的等待内容(笑话/典故等)
    def get_waiting_content(self):
        """获取等待时展示的内容（笑话/典故等）

        当用户等待检测结果时，提供趣味内容展示，提升用户体验。
        内容类型随机选择：笑话(joke)、故事(story)、成语典故(idiom)等。

        请求参数（query参数）：
            无

        返回数据：
            content: 内容文本
            type: 内容类型（joke/story/idiom）
            interval: 内容切换间隔时间（秒）

        Returns:
            flask.Response: JSON格式的响应对象，包含等待内容和切换间隔

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        # 可选的内容类型列表（包含笑话、故事、成语、名言、人物介绍）
        content_types = ["joke", "story", "idiom", "quote", "figure"]
        # 随机选择一种内容类型，确保用户每次看到不同类型的内容
        content_type = CommonHelper.random_choice(content_types)
        # 从内容服务获取对应类型的内容
        content = self.content_service.get_content(content_type)

        return jsonify(
            success_response(
                data={
                    "content": content,
                    "type": content_type,
                    "interval": self.config.WAITING_CONTENT_INTERVAL,
                },
                message="获取成功",
            )
        )
