#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero智能体大脑
"""

from typing import List, Dict, Any
from .reasoning_engine import ReasoningEngine
from ..utils.qwen_vl_manager import QwenVLManager


class ZeroBrain:
    """Zero智能体大脑"""

    def __init__(self, config, logger=None):
        # 初始化配置
        self.config = config
        self.logger = logger
        # 初始化Qwen-VL服务管理器
        self.qwen_manager = QwenVLManager(config, logger)
        # 确保Qwen-VL服务就绪
        self._ensure_service_ready()
        # 初始化推理引擎
        self.reasoning_engine = ReasoningEngine(config, logger)

    # 确保Qwen-VL服务就绪
    def _ensure_service_ready(self):
        """确保Qwen-VL服务就绪"""
        if self.logger:
            self.logger.info("初始化Qwen-VL服务管理器...")

        if self.qwen_manager.ensure_service_ready():
            # 获取模型最大上下文窗口大小
            max_context = self.qwen_manager.get_max_context_length()
            # 更新配置中的最大上下文窗口大小
            if max_context and max_context != self.config.AGENT_MAX_MODEL_LEN:
                self.config.AGENT_MAX_MODEL_LEN = max_context
                if self.logger:
                    self.logger.info(f"更新最大上下文窗口: {max_context}")
        else:
            if self.logger:
                self.logger.error("Qwen-VL服务启动失败，智能体功能无法使用")

    # 思考并生成响应（非流式）
    def think(
        self,
        user_message: str,
        user_files: List[str] = None,
        session_id: str = None,
        history: List[Dict] = None,
    ) -> Dict[str, Any]:
        """思考并生成响应（非流式）

        Args:
            user_message: 用户消息
            user_files: 用户上传的文件列表
            session_id: 会话ID
            history: 历史对话记录

        Returns:
            思考结果
        """
        return self.reasoning_engine.reason(
            user_message, user_files, session_id, history
        )

    # 思考并生成响应（流式）
    def think_stream(
        self,
        user_message: str,
        user_files: List[str] = None,
        session_id: str = None,
        history: List[Dict] = None,
    ):
        """思考并生成响应（流式）

        Args:
            user_message: 用户消息
            user_files: 用户上传的文件列表
            session_id: 会话ID
            history: 历史对话记录

        Yields:
            流式输出的内容
        """
        return self.reasoning_engine.reason_stream(
            user_message, user_files, session_id, history
        )

    # 执行工具调用
    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """执行工具调用"""
        return self.reasoning_engine.execute_tool(tool_name, args)

    # 获取记忆管理器
    def get_memory_manager(self):
        """获取记忆管理器"""
        return self.reasoning_engine.memory_manager

    # 获取Qwen-VL服务管理器
    def get_qwen_manager(self):
        """获取Qwen-VL服务管理器"""
        return self.qwen_manager
