#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能体对话接口业务逻辑模块

本模块实现了智能体对话API功能，使用Zero智能体处理用户消息。

主要功能：
    - 接收用户的对话文本和上传的图片文件
    - 使用Zero智能体进行意图识别和推理
    - 支持流式输出（打字机效果）
    - 返回Token使用情况和记忆状态
    - 支持手动压缩短期记忆
"""

import os
import time
import traceback
import json
import requests
from typing import List
from flask import request, jsonify, Response, stream_with_context
from datetime import datetime

from core import ValidationException, error_response, success_response
from utils import FileHelper, CommonHelper, LoggerHelper
from agent.body import ZeroBody


class ChatAPI:
    """智能体对话API类

    本类负责处理智能体对话相关的HTTP请求。
    使用Zero智能体进行意图识别、推理和工具调用。

    Attributes:
        config: 系统配置对象
        logger: 日志记录器对象
        body: Zero智能体身体实例
        sessions: 会话存储字典
    """

    def __init__(self, config, logger):
        """初始化智能体对话API实例

        Args:
            config: 配置对象
            logger: 日志记录器
        """
        self.config = config
        self.logger = logger
        self.body = ZeroBody(config, logger)
        self.sessions = {}

    def chat(self):
        """智能体对话主接口

        接收用户的对话文本和上传的图片文件，返回AI生成的回复。

        请求参数（form-data格式）：
            text: 用户输入的对话文本
            timestamp: 请求时间戳（可选）
            stream: 是否使用流式输出（"true"/"false"，默认true）
            session_id: 会话ID（可选，不传则创建新会话）
            positiveSampleFile: 正样本文件列表（可选）
            detectSampleFile: 待检测样本文件列表（可选）

        返回数据（流式）：
            纯文本流，逐字符输出回复内容
            最后一行输出JSON格式的元数据：{"token_usage": {...}, "should_compress": bool}

        Returns:
            flask.Response: 流式文本响应或JSON响应
        """
        try:
            user_text = request.form.get("text", "").strip()
            timestamp = request.form.get("timestamp", CommonHelper.generate_timestamp())
            use_stream = request.form.get("stream", "true").lower() == "true"
            session_id = request.form.get("session_id", "")

            positive_files = []
            detect_files = []

            positive_uploads = request.files.getlist("positiveSampleFile")
            detect_uploads = request.files.getlist("detectSampleFile")

            self.logger.info(
                f"收到上传文件: positiveSampleFile={len(positive_uploads)}, detectSampleFile={len(detect_uploads)}"
            )

            if positive_uploads:
                self.logger.info(
                    f"正样本文件列表: {[f.filename for f in positive_uploads]}"
                )
            if detect_uploads:
                self.logger.info(
                    f"待检测文件列表: {[f.filename for f in detect_uploads]}"
                )

            if positive_uploads or detect_uploads:
                chat_dir = os.path.join(self.config.UPLOADS_DIR, "agent", timestamp)
                normal_dir = os.path.join(chat_dir, "normal")
                detect_dir = os.path.join(chat_dir, "aim_detect")

                FileHelper.ensure_dir(normal_dir)
                FileHelper.ensure_dir(detect_dir)

                positive_files = FileHelper.save_uploaded_files(
                    positive_uploads, normal_dir
                )
                detect_files = FileHelper.save_uploaded_files(
                    detect_uploads, detect_dir
                )

                self.logger.info(f"保存正样本文件: {positive_files}")
                self.logger.info(f"保存待检测文件: {detect_files}")

            if not session_id:
                return error_response("会话ID不能为空")

            all_files = positive_files + detect_files

            self.logger.info(
                f"智能体对话 {session_id}，用户文本: '{user_text[:50]}...'，上传文件{len(all_files)}个"
            )

            if all_files:
                self.logger.info(f"所有文件列表: {all_files}")
                for f in all_files:
                    if os.path.exists(f):
                        file_size = os.path.getsize(f)
                        self.logger.info(f"文件存在: {f}, 大小: {file_size} bytes")
                    else:
                        self.logger.error(f"文件不存在: {f}")

            if use_stream:
                return Response(
                    self._stream_generator_real(session_id, user_text, all_files),
                    mimetype="text/plain",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

            result = self.body.process_message(session_id, user_text, all_files)

            if not result.get("success"):
                return error_response(result.get("error", "处理失败"))

            action = result.get("action", "")
            reply = result.get("response", "")
            token_usage = result.get("token_usage", {})
            should_compress = result.get("should_compress", False)

            return jsonify(
                success_response(
                    data={
                        "reply": reply,
                        "session_id": session_id,
                        "timestamp": timestamp,
                        "token_usage": token_usage,
                        "should_compress": should_compress,
                        "action": action,
                    },
                    message="对话完成",
                )
            )

        except Exception as e:
            self.logger.error(f"智能体接口异常: {traceback.format_exc()}")
            return error_response("对话失败", str(e))

    def _stream_generator(
        self, full_text: str, token_usage: dict, should_compress: bool
    ):
        """流式输出生成器（旧版本，已弃用）"""
        for char in full_text:
            yield char
            time.sleep(0.01)

        metadata = json.dumps(
            {"token_usage": token_usage, "should_compress": should_compress},
            ensure_ascii=False,
        )
        yield f"\n\n[ZERO_METADATA]{metadata}[/ZERO_METADATA]"

    def _stream_generator_real(
        self, session_id: str, user_text: str, user_files: List[str]
    ):
        """真正的流式输出生成器

        Args:
            session_id: 会话ID
            user_text: 用户文本
            user_files: 用户上传的文件

        Yields:
            str: 流式输出的内容，包含状态标记和文本内容
        """
        try:
            for chunk in self.body.process_message_stream(
                session_id, user_text, user_files
            ):
                yield chunk

            token_usage = self.body.get_token_usage()
            should_compress = self.body.memory_manager.should_compress()

            metadata = json.dumps(
                {"token_usage": token_usage, "should_compress": should_compress},
                ensure_ascii=False,
            )
            yield f"\n\n[ZERO_METADATA]{metadata}[/ZERO_METADATA]"

        except Exception as e:
            self.logger.error(f"流式输出异常: {e}")
            yield f"[ERROR]{str(e)}[/ERROR]"

    def get_token_usage(self):
        """获取当前Token使用情况"""
        try:
            token_usage = self.body.get_token_usage()
            return jsonify(success_response(data=token_usage))
        except Exception as e:
            self.logger.error(f"获取Token使用情况失败: {e}")
            return error_response("获取失败", str(e))

    def compress_memory(self):
        """手动压缩短期记忆"""
        try:
            session_id = request.get_json().get("session_id", "")
            result = self.body.compress_memory()
            return jsonify(success_response(data=result))
        except Exception as e:
            self.logger.error(f"压缩记忆失败: {e}")
            return error_response("压缩失败", str(e))

    def feedback(self):
        """用户反馈API"""
        try:
            data = request.get_json()
            msg_id = data.get("msg_id", "")
            feedback = data.get("feedback", "")
            session_id = data.get("session_id", "")

            self.body.record_feedback(session_id, msg_id, feedback)

            if self.logger:
                self.logger.info(
                    f"用户反馈: msg_id={msg_id}, feedback={feedback}, session_id={session_id}"
                )

            return jsonify(success_response(message="反馈已记录"))
        except Exception as e:
            self.logger.error(f"记录反馈失败: {e}")
            return error_response("记录失败", str(e))

    def get_session_info(self, session_id: str):
        """获取会话信息"""
        try:
            if session_id in self.sessions:
                return jsonify(success_response(data=self.sessions[session_id]))
            return error_response("会话不存在")
        except Exception as e:
            self.logger.error(f"获取会话信息失败: {e}")
            return error_response("获取失败", str(e))

    def end_session(self, session_id: str):
        """结束会话"""
        try:
            self.body.end_session(session_id)
            if session_id in self.sessions:
                del self.sessions[session_id]
            return jsonify(success_response(message="会话已结束"))
        except Exception as e:
            self.logger.error(f"结束会话失败: {e}")
            return error_response("结束失败", str(e))

    def get_model_info(self):
        """获取模型信息 - 返回最大上下文窗口大小"""
        try:
            max_context_len = self.body.get_max_context_length()
            return jsonify(
                success_response(data={"max_context_length": max_context_len})
            )
        except Exception as e:
            self.logger.error(f"获取模型信息失败: {e}")
            return jsonify(
                success_response(
                    data={"max_context_length": self.config.AGENT_MAX_MODEL_LEN}
                )
            )

    def get_conversations(self):
        """获取会话列表（支持搜索）"""
        try:
            keyword = request.args.get("keyword", "")
            conversations = self.body.get_conversations(keyword=keyword)
            return jsonify(success_response(data=conversations))
        except Exception as e:
            self.logger.error(f"获取会话列表失败: {e}")
            return error_response("获取失败", str(e))

    def create_conversation(self):
        """创建新对话"""
        try:
            data = request.get_json(silent=True)
            title = data.get("title") if isinstance(data, dict) else None
            result = self.body.create_conversation(title)
            if result.get("success"):
                return jsonify(success_response(data=result))
            return error_response(result.get("error", "创建失败"))
        except Exception as e:
            self.logger.error(f"创建对话失败: {e}")
            return error_response("创建失败", str(e))

    def get_conversation_history(self, session_id: str):
        """获取会话历史记录（支持分页）"""
        try:
            limit = int(request.args.get("limit", 3))
            offset = int(request.args.get("offset", 0))
            history = self.body.get_conversation_history(session_id, limit, offset)
            if history:
                return jsonify(success_response(data=history))
            return error_response("会话不存在")
        except Exception as e:
            self.logger.error(f"获取会话历史失败: {e}")
            return error_response("获取失败", str(e))

    def get_full_conversation_history(self, session_id: str):
        """获取完整会话历史"""
        try:
            history = self.body.get_full_conversation_history(session_id)
            if history:
                return jsonify(success_response(data=history))
            return error_response("会话不存在")
        except Exception as e:
            self.logger.error(f"获取完整会话历史失败: {e}")
            return error_response("获取失败", str(e))

    def update_conversation_title(self):
        """更新会话标题"""
        try:
            data = request.get_json()
            session_id = data.get("session_id", "")
            title = data.get("title", "")

            result = self.body.update_conversation_title(session_id, title)
            if result.get("success"):
                return jsonify(success_response(data=result))
            return jsonify(error_response(result.get("error", "更新失败")))
        except Exception as e:
            self.logger.error(f"更新会话标题失败: {e}")
            return error_response("更新失败", str(e))

    def delete_conversation(self, session_id: str):
        """删除对话（移动到trash）"""
        try:
            result = self.body.delete_conversation(session_id)
            if result.get("success"):
                return jsonify(success_response(message=result.get("message")))
            return jsonify(error_response(result.get("error", "删除失败")))
        except Exception as e:
            self.logger.error(f"删除对话失败: {e}")
            return error_response("删除失败", str(e))

    def record_last_conversation(self):
        """记录上次退出时的会话"""
        try:
            data = request.get_json()
            session_id = data.get("session_id", "")
            self.body.record_last_conversation(session_id)
            return jsonify(success_response(message="已记录"))
        except Exception as e:
            self.logger.error(f"记录上次会话失败: {e}")
            return error_response("记录失败", str(e))

    def get_last_conversation(self):
        """获取上次退出时的会话"""
        try:
            session_id = self.body.get_last_conversation()
            return jsonify(success_response(data={"session_id": session_id}))
        except Exception as e:
            self.logger.error(f"获取上次会话失败: {e}")
            return error_response("获取失败", str(e))

    def open_conversation(self):
        """打开指定标题的对话"""
        try:
            data = request.get_json()
            title = data.get("title", "")
            result = self.body.open_conversation(title)
            if result:
                return jsonify(success_response(data=result))
            return error_response("对话不存在")
        except Exception as e:
            self.logger.error(f"打开对话失败: {e}")
            return error_response("打开失败", str(e))

    def get_memory(self):
        """获取智能体记忆内容"""
        try:
            memory_manager = self.body.get_memory_manager()
            short_term = memory_manager.short_term.get_memories()
            long_term = memory_manager.long_term.get_memories()

            return jsonify(
                success_response(
                    data={"short_term": short_term, "long_term": long_term}
                )
            )
        except Exception as e:
            self.logger.error(f"获取记忆失败: {e}")
            return error_response("获取失败", str(e))

    def speech_to_text(self):
        """语音转文字接口

        将用户上传的音频文件转发到ASR独立服务进行语音识别，
        返回识别后的文本内容，并保存音频文件到memory文件夹。

        请求参数（form-data格式）：
            audio: 音频文件（支持wav, mp3, webm等格式）
            language: 语言类型（默认zh，可选auto/en/yue/ja/ko）
            chat_id: 对话ID（用于保存音频到对应对话目录）

        Returns:
            flask.Response: JSON格式的响应，包含识别结果
        """
        try:
            self.logger.info("===== 语音转文字接口 =====")

            if "audio" not in request.files:
                self.logger.error("语音转文字: 未上传音频文件")
                return error_response("未上传音频文件", status_code=400)

            audio_file = request.files["audio"]
            language = request.form.get("language", "zh")
            chat_id = request.form.get("chat_id", "")

            self.logger.info(f"语音转文字: 收到音频文件")
            self.logger.info(f"语音转文字: 文件名={audio_file.filename}")
            self.logger.info(f"语音转文字: MIME类型={audio_file.mimetype}")
            self.logger.info(f"语音转文字: 语言={language}")
            self.logger.info(f"语音转文字: 对话ID={chat_id}")

            audio_data = audio_file.stream.read()
            self.logger.info(f"语音转文字: 读取音频数据大小={len(audio_data)} bytes")

            if len(audio_data) < 100:
                self.logger.error(
                    f"语音转文字: 音频数据太小，可能录音失败，大小={len(audio_data)} bytes"
                )
                return error_response("音频数据无效，可能录音失败", status_code=400)

            self.save_audio_to_memory(audio_data, audio_file.filename, chat_id)

            asr_url = f"http://{self.config.ASR_HOST}:{self.config.ASR_PORT}/api/asr/transcribe"
            self.logger.info(f"语音转文字: 请求ASR服务: {asr_url}")

            files = {"audio": (audio_file.filename, audio_data, audio_file.mimetype)}
            data = {"language": language}

            start_time = time.time()
            resp = requests.post(
                asr_url, files=files, data=data, timeout=self.config.ASR_TIMEOUT
            )
            end_time = time.time()

            self.logger.info(
                f"语音转文字: ASR服务响应耗时: {(end_time - start_time):.2f}秒"
            )
            self.logger.info(f"语音转文字: HTTP状态码: {resp.status_code}")

            resp_json = resp.json()
            self.logger.info(f"语音转文字: ASR响应内容: {resp_json}")

            if resp_json.get("success"):
                text = resp_json.get("text", "")
                duration = resp_json.get("duration", 0)
                self.logger.info(
                    f"语音转文字: 识别成功，文本='{text[:100]}...'，时长={duration}秒"
                )
                return jsonify(
                    success_response(
                        data={
                            "text": text,
                            "duration": duration,
                            "language": resp_json.get("language", "zh"),
                        }
                    )
                )
            else:
                error_msg = resp_json.get(
                    "detail", resp_json.get("message", "语音识别失败")
                )
                self.logger.error(f"语音转文字: 识别失败 - {error_msg}")
                return error_response(error_msg, status_code=500)

        except requests.exceptions.Timeout:
            self.logger.error("语音转文字: ASR服务请求超时")
            return error_response("语音识别服务超时", status_code=504)
        except requests.exceptions.ConnectionError:
            self.logger.error("语音转文字: ASR服务连接失败")
            return error_response(
                "语音识别服务连接失败，请检查服务是否启动", status_code=503
            )
        except Exception as e:
            self.logger.error(f"语音转文字异常: {e}")
            import traceback

            self.logger.error(f"语音转文字异常堆栈:\n{traceback.format_exc()}")
            return error_response("语音转文字失败", str(e), 500)

    def save_audio_to_memory(self, audio_data, filename, chat_id):
        """保存音频文件到memory文件夹

        根据对话标题创建文件夹，音频文件用时间戳命名。

        Args:
            audio_data: 音频数据（字节）
            filename: 原始文件名
            chat_id: 对话ID
        """
        try:
            if not chat_id:
                self.logger.warning("语音转文字: 未提供chat_id，跳过音频保存")
                return

            self.logger.info("语音转文字: 开始保存音频文件")

            conversations = self.body.get_conversations()
            chat_info = next((c for c in conversations if c.get("id") == chat_id), None)

            if not chat_info:
                self.logger.warning(
                    f"语音转文字: 未找到对话信息，chat_id={chat_id}，使用默认目录保存"
                )
                chat_title = "untitled"
            else:
                chat_title = chat_info.get("title", "untitled")
            safe_title = (
                chat_title.replace("/", "_").replace("\\", "_").replace(":", "_")
            )
            self.logger.info(f"语音转文字: 对话标题={chat_title}")

            memory_audio_dir = os.path.join(
                self.config.BASE_DIR, "memory", "voice", safe_title
            )
            os.makedirs(memory_audio_dir, exist_ok=True)
            self.logger.info(f"语音转文字: 音频保存目录={memory_audio_dir}")

            timestamp = int(time.time() * 1000)
            ext = os.path.splitext(filename)[1] or ".wav"
            audio_filename = f"{timestamp}{ext}"

            audio_path = os.path.join(memory_audio_dir, audio_filename)

            self.logger.info(f"语音转文字: 音频数据大小={len(audio_data)} bytes")

            with open(audio_path, "wb") as f:
                f.write(audio_data)

            self.logger.info(f"语音转文字: 音频文件已保存: {audio_path}")

        except Exception as e:
            self.logger.error(f"语音转文字: 保存音频文件失败: {e}")
            import traceback

            self.logger.error(f"语音转文字: 保存失败堆栈:\n{traceback.format_exc()}")
