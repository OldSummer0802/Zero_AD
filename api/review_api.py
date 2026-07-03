#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
复核入库接口业务逻辑模块

本模块负责检测结果的人工复核和数据入库功能，是系统闭环反馈的重要环节。
通过人工复核，可以不断完善故障库、优化检测模型。

三种入库业务逻辑说明：
    1. 确认入库（confirm_fault）：
        - 业务场景：检测结果为"异常"，经人工确认确实是故障
        - 操作：将该条记录标记为"confirm"来源，存入故障库(fault_library)
        - 意义：扩充正样本故障库，为后续模型训练提供数据

    2. 漏报入库（missed_report）：
        - 业务场景：检测结果为"正常"，但人工发现实际存在故障（漏检）
        - 操作：同时存入漏报库(missed_report_library)和故障库(fault_library)
        - 特殊：支持用户手动标注异常区域（user_bboxes）
        - 来源标记：fault库中标记source为"missed"
        - 意义：记录漏报案例，用于分析和改进检测算法的召回率

    3. 误报入库（false_alarm）：
        - 业务场景：检测结果为"异常"，但经人工确认实际是正常的（误检）
        - 操作：将该条记录存入误报库(false_alarm_library)，状态标记为"正常"
        - 意义：记录误报案例，用于分析和改进检测算法的准确率

库数据查询：
    - 支持查询故障库、漏报库、误报库、检测记录库
    - 为前端复核页面和数据分析提供数据支撑
"""

import json
import traceback
from flask import request, jsonify

from core import error_response, success_response
from storage import DatabaseManager


class ReviewAPI:
    """复核入库API类

    本类负责处理检测结果的人工复核相关请求，实现确认入库、漏报入库、
    误报入库三种核心业务，以及各类库数据的查询功能。

    主要职责：
        - 确认入库：将确认的故障结果存入故障库
        - 漏报入库：将人工发现的漏报案例存入漏报库和故障库
        - 误报入库：将误报案例存入误报库
        - 库数据查询：提供故障库、漏报库、误报库、检测记录的查询接口

    业务价值：
        - 形成人机协同的闭环反馈机制
        - 不断积累高质量的故障样本数据
        - 为算法优化和模型迭代提供数据支撑
        - 统计分析漏报和误报模式，指导系统改进

    Attributes:
        config: 系统配置对象
        logger: 日志记录器对象，用于记录复核操作日志
        db: DatabaseManager数据库管理器对象，用于数据库操作
    """

    def __init__(self, config, logger):
        """初始化复核API实例

        Args:
            config: 配置对象，包含系统运行所需的各项配置参数
            logger: 日志记录器，用于记录接口运行过程中的各类日志

        Returns:
            None

        Raises:
            无显式异常抛出
        """
        self.config = config
        self.logger = logger
        self.db = DatabaseManager()

    def confirm_fault(self):
        """确认入库接口

        将人工确认的故障检测结果存入故障库。
        适用于：检测结果为"异常"，经人工复核确认确实存在故障的场景。

        请求参数（JSON格式）：
            timestamp: 检测批次时间戳
            result: 检测结果对象，包含：
                fileName: 文件名
                confidence: 置信度
                description: 故障描述
                bboxes: 边界框列表
                imagePath: 图片路径
                resultImagePath: 结果图片路径
                method: 检测方法

        返回数据：
            message: 操作成功提示信息

        Returns:
            flask.Response: JSON格式的响应对象，包含操作结果

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        try:
            # 解析请求体中的JSON数据
            data = request.get_json()
            timestamp = data.get("timestamp", "")
            result_data = data.get("result", {})

            # 校验时间戳参数
            if not timestamp:
                return error_response("时间戳不能为空", status_code=400)

            # 将bbox列表序列化为JSON字符串存储
            bbox_str = (
                json.dumps(result_data.get("bboxes", [])) if result_data.get("bboxes") else ""
            )

            # 存入故障库，来源标记为"confirm"（确认入库）
            self.db.insert_fault(
                timestamp,
                {
                    "file_name": result_data.get("fileName", ""),
                    "status": "异常",
                    "confidence": result_data.get("confidence", 0.0),
                    "description": result_data.get("description", ""),
                    "bbox": bbox_str,
                    "image_path": result_data.get("imagePath", ""),
                    "result_image_path": result_data.get("resultImagePath", ""),
                    "method": result_data.get("method", ""),
                    "source": "confirm",
                },
            )

            self.logger.info(f"确认入库成功 - timestamp={timestamp}, file={result_data.get('fileName', '')}")
            return jsonify(success_response(message="确认入库成功"))

        except Exception as e:
            self.logger.error(f"确认入库异常: {traceback.format_exc()}")
            return error_response("确认入库失败", str(e))

    def batch_confirm_fault(self):
        """批量确认入库接口

        将当前页的所有异常检测结果批量存入故障库。
        适用于用户需要一次性确认多个异常结果的场景，提高工作效率。

        请求参数（JSON格式）：
            timestamp: 检测批次时间戳
            results: 检测结果列表，每个元素包含：
                fileName: 文件名
                confidence: 置信度
                description: 故障描述
                bboxes: 边界框列表
                imagePath: 图片路径
                resultImagePath: 结果图片路径
                method: 检测方法

        返回数据：
            message: 操作成功提示信息
            count: 成功入库的数量

        Returns:
            flask.Response: JSON格式的响应对象，包含操作结果和入库数量

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        try:
            # 解析请求体中的JSON数据
            data = request.get_json()
            timestamp = data.get("timestamp", "")
            results_list = data.get("results", [])

            # 校验必要参数
            if not timestamp:
                return error_response("时间戳不能为空", status_code=400)
            if not results_list:
                return error_response("检测结果列表不能为空", status_code=400)

            # 统计成功入库的数量
            success_count = 0

            # 遍历所有检测结果，逐条存入故障库
            for result_data in results_list:
                # 将bbox列表序列化为JSON字符串存储
                bbox_str = (
                    json.dumps(result_data.get("bboxes", [])) if result_data.get("bboxes") else ""
                )

                # 存入故障库，来源标记为"batch_confirm"（批量确认入库）
                self.db.insert_fault(
                    timestamp,
                    {
                        "file_name": result_data.get("fileName", ""),
                        "status": "异常",
                        "confidence": result_data.get("confidence", 0.0),
                        "description": result_data.get("description", ""),
                        "bbox": bbox_str,
                        "image_path": result_data.get("imagePath", ""),
                        "result_image_path": result_data.get("resultImagePath", ""),
                        "method": result_data.get("method", ""),
                        "source": "batch_confirm",
                    },
                )
                success_count += 1

            self.logger.info(f"批量确认入库成功 - timestamp={timestamp}, count={success_count}")
            return jsonify(success_response(message=f"成功入库 {success_count} 条记录", data={"count": success_count}))

        except Exception as e:
            self.logger.error(f"批量确认入库异常: {traceback.format_exc()}")
            return error_response("批量确认入库失败", str(e))

    def missed_report(self):
        """漏报入库接口

        将人工发现的漏报案例同时存入漏报库和故障库。
        适用于：检测结果为"正常"，但人工复核发现实际存在故障的场景。
        支持用户手动标注异常区域（user_bboxes）。

        业务逻辑：
            1. 将漏报记录存入漏报库（missed_report_library）
            2. 同时将故障信息存入故障库（fault_library），来源标记为"missed"
            3. 保留用户手动标注的边界框（user_bbox）

        请求参数（JSON格式）：
            timestamp: 检测批次时间戳
            result: 检测结果对象
            userBboxes: 用户手动标注的边界框列表

        返回数据：
            message: 操作成功提示信息

        Returns:
            flask.Response: JSON格式的响应对象，包含操作结果

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        try:
            # 解析请求体中的JSON数据
            data = request.get_json()
            timestamp = data.get("timestamp", "")
            result_data = data.get("result", {})
            user_bboxes = data.get("userBboxes", [])

            # 校验时间戳参数
            if not timestamp:
                return error_response("时间戳不能为空", status_code=400)

            # 将bbox列表序列化为JSON字符串存储
            bbox_str = (
                json.dumps(result_data.get("bboxes", [])) if result_data.get("bboxes") else ""
            )
            # 用户手动标注的边界框
            user_bbox_str = json.dumps(user_bboxes) if user_bboxes else ""

            # 第一步：存入漏报库
            self.db.insert_missed_report(
                timestamp,
                {
                    "file_name": result_data.get("fileName", ""),
                    "status": "异常",
                    "confidence": result_data.get("confidence", 0.0),
                    "description": result_data.get("description", ""),
                    "bbox": bbox_str,
                    "image_path": result_data.get("imagePath", ""),
                    "result_image_path": result_data.get("resultImagePath", ""),
                    "method": result_data.get("method", ""),
                    "user_bbox": user_bbox_str,
                },
            )

            # 第二步：同时存入故障库，来源标记为"missed"（漏报入库）
            self.db.insert_fault(
                timestamp,
                {
                    "file_name": result_data.get("fileName", ""),
                    "status": "异常",
                    "confidence": result_data.get("confidence", 0.0),
                    "description": result_data.get("description", ""),
                    "bbox": bbox_str,
                    "image_path": result_data.get("imagePath", ""),
                    "result_image_path": result_data.get("resultImagePath", ""),
                    "method": result_data.get("method", ""),
                    "source": "missed",
                    "user_bbox": user_bbox_str,
                },
            )

            self.logger.info(f"漏报入库成功 - timestamp={timestamp}, file={result_data.get('fileName', '')}")
            return jsonify(success_response(message="漏报入库成功"))

        except Exception as e:
            self.logger.error(f"漏报入库异常: {traceback.format_exc()}")
            return error_response("漏报入库失败", str(e))

    def false_alarm(self):
        """误报入库接口

        将误报案例存入误报库。
        适用于：检测结果为"异常"，但经人工复核确认实际是正常的场景。

        业务逻辑：
            1. 将误报记录存入误报库（false_alarm_library）
            2. 状态标记为"正常"（因为实际是正常的）
            3. 保留原始检测的bbox信息，用于分析误报模式

        请求参数（JSON格式）：
            timestamp: 检测批次时间戳
            result: 检测结果对象

        返回数据：
            message: 操作成功提示信息

        Returns:
            flask.Response: JSON格式的响应对象，包含操作结果

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        try:
            # 解析请求体中的JSON数据
            data = request.get_json()
            timestamp = data.get("timestamp", "")
            result_data = data.get("result", {})

            # 校验时间戳参数
            if not timestamp:
                return error_response("时间戳不能为空", status_code=400)

            # 将bbox列表序列化为JSON字符串存储
            bbox_str = (
                json.dumps(result_data.get("bboxes", [])) if result_data.get("bboxes") else ""
            )

            # 存入误报库，状态标记为"正常"（实际是正常的）
            self.db.insert_false_alarm(
                timestamp,
                {
                    "file_name": result_data.get("fileName", ""),
                    "status": "正常",
                    "confidence": result_data.get("confidence", 0.0),
                    "description": result_data.get("description", ""),
                    "bbox": bbox_str,
                    "image_path": result_data.get("imagePath", ""),
                    "result_image_path": result_data.get("resultImagePath", ""),
                    "method": result_data.get("method", ""),
                },
            )

            self.logger.info(f"误报入库成功 - timestamp={timestamp}, file={result_data.get('fileName', '')}")
            return jsonify(success_response(message="误报入库成功"))

        except Exception as e:
            self.logger.error(f"误报入库异常: {traceback.format_exc()}")
            return error_response("误报入库失败", str(e))

    def get_library_data(self):
        """获取库数据接口

        根据指定的库类型，查询对应的库数据。
        支持查询：故障库、漏报库、误报库、检测记录库。

        请求参数（query参数）：
            type: 库类型，可选值：
                - fault: 故障库
                - missed: 漏报库
                - false: 误报库
                - records: 检测记录库

        返回数据：
            list: 对应库的数据列表

        Returns:
            flask.Response: JSON格式的响应对象，包含库数据列表

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        try:
            # 从URL参数中获取库类型
            library_type = request.args.get("type", "")

            # 根据库类型调用不同的查询方法
            if library_type == "fault":
                # 故障库：所有确认的故障样本（包括确认入库和漏报入库）
                data = self.db.get_fault_library()
            elif library_type == "missed":
                # 漏报库：所有被漏检的案例
                data = self.db.get_missed_report_library()
            elif library_type == "false":
                # 误报库：所有被误检的案例
                data = self.db.get_false_alarm_library()
            elif library_type == "records":
                # 检测记录库：所有历史检测批次记录
                data = self.db.get_all_detection_records()
            else:
                return error_response("无效的库类型", status_code=400)

            return jsonify(success_response(data=data, message="获取成功"))

        except Exception as e:
            self.logger.error(f"获取库数据异常: {traceback.format_exc()}")
            return error_response("获取库数据失败", str(e))
