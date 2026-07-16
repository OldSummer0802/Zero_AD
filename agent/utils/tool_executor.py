#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具执行调度器

根据模型返回的工具名和参数，自动匹配并执行对应工具
"""

from typing import Dict, Any
from ..tools import SearchTool, CalculatorTool, ImageTool, TimeTool, FileTool, MemoryTool
from ..memory import MemoryManager


class ToolExecutor:
    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger
        self.memory_manager = MemoryManager(config, logger)
        self._body = None
        self._current_session_id = None
        self._init_tools()
    
    def set_body(self, body):
        self._body = body
    
    def set_session_id(self, session_id):
        self._current_session_id = session_id

    def _init_tools(self):
        """初始化工具实例"""
        self.search_tool = SearchTool(self.config, self.memory_manager, self.logger)
        self.calculator_tool = CalculatorTool(self.config, self.logger)
        self.image_tool = ImageTool(self.config, self.logger)
        self.time_tool = TimeTool(self.config, self.logger)
        self.file_tool = FileTool(self.config, self.logger)
        self.memory_tool = MemoryTool(self.config, self.memory_manager, self.logger)

        self.tool_map = {
            "search_library": self.search_tool.search_all_libraries,
            "search_memory": self.search_tool.search_memory,
            "search_history": self.search_tool.search_history,
            "web_search": self.search_tool.web_search,
            "search_fault_library": self.search_tool.search_fault_library,
            "search_missed_library": self.search_tool.search_missed_library,
            "search_false_alarm_library": self.search_tool.search_false_alarm_library,
            "search_short_term": self.search_tool.search_short_term,
            "search_long_term": self.search_tool.search_long_term,
            "get_recent_memory": self.search_tool.get_recent_memory,
            "calculate": self.calculator_tool.calculate,
            "matrix_multiply": self.calculator_tool.matrix_multiply,
            "matrix_inverse": self.calculator_tool.matrix_inverse,
            "matrix_determinant": self.calculator_tool.matrix_determinant,
            "get_current_time": self.time_tool.get_current_time,
            "get_date": self.time_tool.get_date,
            "get_time": self.time_tool.get_time,
            "get_year": self.time_tool.get_year,
            "get_month": self.time_tool.get_month,
            "get_day": self.time_tool.get_day,
            "get_hour": self.time_tool.get_hour,
            "get_minute": self.time_tool.get_minute,
            "get_second": self.time_tool.get_second,
            "read_file": self.file_tool.read_file,
            "write_file": self.file_tool.write_file,
            "search_files": self.file_tool.search_files,
            "list_files": self.file_tool.list_files,
            "crop_and_zoom": self.image_tool.crop_and_zoom,
            "compress_memory": self.memory_manager.compress_short_term_memory,
            "save_memory": self.memory_tool.save_memory,
            "save_structured_memory": self.memory_tool.save_structured_memory,
            "extract_and_save": self.memory_tool.extract_and_save,
            "search_long_term_memory": self.memory_tool.search_memory,
            "compress_and_save": self.memory_tool.compress_and_save,
            "get_current_conversation_title": self.get_current_conversation_title,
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

    def get_current_conversation_title(self) -> Dict[str, Any]:
        """获取当前对话标题名"""
        try:
            if not self._body or not self._current_session_id:
                return {"success": False, "message": "无法获取当前对话标题"}
            
            conversation = self._body.conversations.get(self._current_session_id)
            if not conversation:
                return {"success": False, "message": "会话不存在"}
            
            title = conversation.get("title", "未命名对话")
            return {"success": True, "title": title}
        except Exception as e:
            if self.logger:
                self.logger.error(f"获取当前对话标题失败: {e}")
            return {"success": False, "message": f"获取失败: {str(e)}"}

    def get_available_tools(self) -> Dict[str, Any]:
        """获取所有可用工具列表"""
        return {
            "tools": list(self.tool_map.keys()),
            "count": len(self.tool_map),
        }
