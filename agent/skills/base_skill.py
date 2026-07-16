#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
技能统一抽象基类
所有代码式、MD式技能均继承此类，对外行为完全一致
"""
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional


class BaseSkill(ABC):
    skill_name: str = "base_skill"
    skill_display_name: str = "基础技能"
    skill_description: str = "技能基类"
    skill_keywords: List[str] = []
    skill_version: str = "1.0.0"
    skill_params: Dict[str, Any] = {}
    required_tools: List[str] = []

    def __init__(self, config=None, logger=None, tool_executor=None, body=None, **kwargs):
        self.config = config
        self.logger = logger
        self.tool_executor = tool_executor
        self.body = body
        self.openai_tools = kwargs.get('openai_tools', [])

    def _log(self, msg: str, level: str = "info"):
        if self.logger:
            log_func = getattr(self.logger, level, self.logger.info)
            log_func(f"[Skill-{self.skill_name}] {msg}")

    def validate_params(self, params: Dict[str, Any]) -> bool:
        required_fields = self.skill_params.get("required", [])
        for field in required_fields:
            if field not in params:
                raise ValueError(f"缺少必填参数: {field}")
        return True

    @abstractmethod
    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        pass

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.time()
        try:
            self._log(f"开始执行，入参字段: {list(params.keys())}")
            self.validate_params(params)

            result_data = self.run(params)

            cost_time = round(time.time() - start_time, 3)
            self._log(f"执行成功，耗时 {cost_time}s")

            return {
                "success": True,
                "message": "执行成功",
                "data": result_data,
                "cost_time": cost_time,
                "skill_name": self.skill_name
            }

        except Exception as e:
            cost_time = round(time.time() - start_time, 3)
            self._log(f"执行失败: {str(e)}", level="error")
            return {
                "success": False,
                "message": f"技能执行失败: {str(e)}",
                "data": None,
                "cost_time": cost_time,
                "skill_name": self.skill_name
            }