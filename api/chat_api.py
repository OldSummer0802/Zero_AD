#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能体对话接口业务逻辑模块

本模块实现了智能体对话API功能，当前为Mock实现版本。
通过随机加载本地Markdown模板文件来模拟大语言模型的回复效果，
用于前端开发调试和功能演示。

Mock实现说明：
    - 不调用真实的大语言模型API
    - 从 test/mock_llm 目录下随机选择一个Markdown模板文件
    - 替换模板中的占位变量（正样本数量、检测样本数量）
    - 支持流式输出模拟（逐字符发送，模拟打字机效果）
    - 支持接收上传的正样本和待检测图片文件

后续规划：
    - 接入真实的大语言模型API
    - 实现基于上传图片的智能分析
    - 支持多轮对话上下文
    - 提供故障诊断建议和解决方案
"""

import os
import random
import time
import traceback
from flask import request, jsonify, Response
from datetime import datetime

from core import ValidationException, error_response, success_response
from utils import FileHelper, CommonHelper, LoggerHelper


class ChatAPI:
    """智能体对话API类（Mock实现）

    本类负责处理智能体对话相关的HTTP请求，当前为Mock实现版本。
    通过本地Markdown模板模拟大语言模型的回复效果，支持流式输出。

    主要职责：
        - 接收用户的对话文本和上传的图片文件
        - 保存上传的正样本和待检测图片
        - 随机加载Markdown模板模拟AI回复
        - 支持流式输出和非流式输出两种模式
        - 替换模板中的占位变量（样本数量等）

    Mock实现说明：
        - 回复内容来自本地Markdown模板文件（test/mock_llm目录）
        - 模板支持 {{pos_num}} 和 {{det_num}} 变量替换
        - 流式输出通过逐字符yield模拟打字机效果
        - 0.3秒的初始延迟模拟模型思考时间

    Attributes:
        config: 系统配置对象，包含基础目录、上传目录等配置
        logger: 日志记录器对象，用于记录对话日志
        template_dir: Markdown模板文件所在目录路径
    """

    def __init__(self, config, logger):
        """初始化智能体对话API实例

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
        # 拼接模板文件目录路径：BASE_DIR/test/mock_llm
        self.template_dir = os.path.join(config.BASE_DIR, "test", "mock_llm")

    def chat(self):
        """智能体对话主接口

        接收用户的对话文本和上传的图片文件，返回AI生成的回复。
        当前为Mock实现，从本地模板随机选择内容返回。

        请求参数（form-data格式）：
            text: 用户输入的对话文本
            timestamp: 请求时间戳（可选，自动生成）
            stream: 是否使用流式输出（"true"/"false"，默认true）
            positiveSampleFile: 正样本文件列表（可选）
            detectSampleFile: 待检测样本文件列表（可选）

        返回数据（非流式）：
            reply: AI回复的完整文本（Markdown格式）
            timestamp: 对话批次时间戳
            fileCount: 文件数量统计
                positive: 正样本数量
                detect: 待检测样本数量

        返回数据（流式）：
            纯文本流，逐字符输出回复内容

        Returns:
            flask.Response: JSON格式响应或流式文本响应

        Raises:
            无显式异常抛出，异常会被捕获并返回错误响应
        """
        try:
            # ========== 1. 参数解析 ==========
            user_text = request.form.get("text", "").strip()
            timestamp = request.form.get("timestamp", CommonHelper.generate_timestamp())
            # 解析是否使用流式输出
            use_stream = request.form.get("stream", "true").lower() == "true"

            # ========== 2. 创建对话文件目录 ==========
            # 按时间戳在uploads/agent目录下创建独立目录
            chat_dir = os.path.join(self.config.UPLOADS_DIR, "agent", timestamp)
            normal_dir = os.path.join(chat_dir, "normal")      # 正样本目录
            detect_dir = os.path.join(chat_dir, "aim_detect")  # 待检测样本目录

            FileHelper.ensure_dir(normal_dir)
            FileHelper.ensure_dir(detect_dir)

            # ========== 3. 保存上传文件 ==========
            # 保存正样本文件
            positive_files = FileHelper.save_uploaded_files(
                request.files.getlist("positiveSampleFile"), normal_dir
            )
            # 保存待检测样本文件
            detect_files = FileHelper.save_uploaded_files(
                request.files.getlist("detectSampleFile"), detect_dir
            )

            pos_count = len(positive_files)
            det_count = len(detect_files)

            self.logger.info(
                f"智能体对话批次 {timestamp}，上传正样本{pos_count}个，待检测样本{det_count}个 已保存"
            )

            # ========== 4. 生成回复文本（Mock） ==========
            # 从本地模板随机加载Markdown内容
            full_reply = self._load_random_markdown(pos_count, det_count)

            # 模拟模型思考延迟
            time.sleep(0.3)

            # ========== 5. 返回响应 ==========
            # 流式输出模式
            if use_stream:
                return Response(
                    self._mock_stream_generator(full_reply),
                    mimetype="text/plain",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

            # 非流式输出模式
            return jsonify(
                success_response(
                    data={
                        "reply": full_reply,
                        "timestamp": timestamp,
                        "fileCount": {
                            "positive": pos_count,
                            "detect": det_count,
                        },
                    },
                    message="对话完成",
                )
            )

        except Exception as e:
            self.logger.error(f"智能体接口异常: {traceback.format_exc()}")
            return error_response("对话失败", str(e))

    def _load_random_markdown(self, pos_num: int, det_num: int) -> str:
        """随机加载Markdown模板并替换变量（内部方法）

        从模板目录中随机选择一个Markdown文件，读取内容并替换占位变量。
        支持的占位变量：
            {{pos_num}}: 正样本数量
            {{det_num}}: 检测样本数量

        Args:
            pos_num: 正样本文件数量，用于替换模板中的{{pos_num}}变量
            det_num: 待检测样本文件数量，用于替换模板中的{{det_num}}变量

        Returns:
            str: 处理后的Markdown文本内容，变量已替换为实际数值

        Raises:
            无显式异常抛出，异常会被捕获并返回错误提示文本
        """
        try:
            # 扫描模板目录下所有.md文件
            md_files = [f for f in os.listdir(self.template_dir) if f.endswith(".md")]
            # 没有模板文件时返回默认提示
            if not md_files:
                return "# 检测完成\n暂无分析模板文件，请补充llm_templates内markdown模板"

            # 随机选择一个模板文件
            select_file = random.choice(md_files)
            file_path = os.path.join(self.template_dir, select_file)

            # 读取模板文件内容
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # 替换模板中的占位变量
            content = content.replace("{{pos_num}}", str(pos_num))
            content = content.replace("{{det_num}}", str(det_num))

            return content

        except Exception as e:
            self.logger.error(f"加载markdown模板失败: {str(e)}")
            return f"# 检测完成\n加载模板失败: {str(e)}"

    def _mock_stream_generator(self, full_text: str, char_delay: float = 0.015):
        """模拟流式输出生成器（内部方法）

        通过逐字符yield并添加延迟的方式，模拟大语言模型的流式输出效果（打字机效果）。

        Args:
            full_text: 完整的回复文本内容
            char_delay: 每个字符之间的延迟时间，单位为秒，默认0.015秒

        Yields:
            str: 单个字符的文本内容，逐字符产生

        Returns:
            无返回值，使用yield逐字符输出
        """
        for char in full_text:
            yield char
            time.sleep(char_delay)
