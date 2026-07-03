#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
身体模块 - 智能体流程控制中心

负责整体智能体流程的控制、流转、容错等：
- 流程控制：协调大脑、记忆、工具、技能的协作
- 容错机制：超时控制、降级策略、异常处理
- 对话存档：记录对话到json文件，便于后续训练
"""

from .body import ZeroBody

__all__ = ['ZeroBody']