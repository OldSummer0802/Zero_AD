#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
记忆搜索工具

从当前短期记忆、长期记忆文件、长期记忆数据库中搜索指定关键词的记忆信息。
"""

from typing import List, Dict, Any


class MemorySearchTool:
    """记忆搜索工具"""

    def __init__(self, memory_manager, logger=None):
        self.memory_manager = memory_manager
        self.logger = logger

    def search_short_term(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """搜索短期记忆"""
        return self.memory_manager.short_term.search(query, limit)

    def search_long_term(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """搜索长期记忆"""
        return self.memory_manager.long_term.search(query, limit)

    def search_all(self, query: str, limit: int = 5) -> Dict[str, List[Dict[str, Any]]]:
        """搜索所有记忆"""
        return {
            'short_term': self.search_short_term(query, limit),
            'long_term': self.search_long_term(query, limit)
        }

    def get_recent_memory(self, rounds: int = 3) -> List[Dict[str, Any]]:
        """获取最近几轮记忆"""
        memories = self.memory_manager.short_term.get_memory()
        return memories[-rounds:] if len(memories) > rounds else memories