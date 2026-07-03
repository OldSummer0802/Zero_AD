#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具执行调度器

根据模型返回的工具名和参数，自动匹配并执行对应工具
"""

from typing import Dict, Any
from ..tools import SearchTool, CalculatorTool, MemorySearchTool
from ..memory import MemoryManager


class ToolExecutor:
    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger
        self.memory_manager = MemoryManager(config, logger)
        self._init_tools()

    def _init_tools(self):
        """初始化工具实例"""
        self.search_tool = SearchTool(self.config, self.logger)
        self.calculator_tool = CalculatorTool(self.config, self.logger)
        self.memory_search_tool = MemorySearchTool(self.memory_manager, self.logger)

        self.tool_map = {
            "search_library": self.search_tool.search_all_libraries,
            "search_memory": self.memory_search_tool.search_all,
            "calculate": self.calculator_tool.calculate,
            "compress_memory": self.memory_manager.compress_short_term_memory,
        }

    def run_tool(self, tool_name: str, tool_args: Dict) -> Dict[str, Any]:
        """执行单个工具，统一返回格式"""
        if tool_name not in self.tool_map:
            return {"success": False, "message": f"未知工具: {tool_name}"}

        try:
            tool_func = self.tool_map[tool_name]
            result = tool_func(**tool_args)
            if isinstance(result, dict):
                if "success" not in result:
                    result["success"] = True
                return result
            return {"success": True, "data": result}
        except Exception as e:
            if self.logger:
                self.logger.error(f"工具执行异常 {tool_name}: {e}")
            return {"success": False, "message": f"工具执行异常: {str(e)}"}
