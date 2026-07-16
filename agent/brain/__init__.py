#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大脑模块 - 智能体的核心推理引擎

负责理解、推理、感知用户的输入，做出正确的反馈或下一步动作。
底层调用qwen3-vl完成，支持文本、图片、视频处理。

支持多种推理流程：
- ReactReasoningEngine: 基于ReAct范式的推理引擎
"""

from .react_reasoning_engine import ReactReasoningEngine
from .brain import ZeroBrain

__all__ = ["ReactReasoningEngine", "ZeroBrain"]
