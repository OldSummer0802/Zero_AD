#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
搜索工具

支持多种搜索：
- 互联网搜索
- 系统故障库搜索
- 漏报库搜索
- 误报库搜索
- 历史对话记录搜索
"""

import sqlite3
import json
from typing import List, Dict, Any, Optional


class SearchTool:
    """搜索工具"""

    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger
        self.db_path = config.DATABASE_PATH

    def search_fault_library(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """搜索故障库"""
        return self._search_table('fault_library', query, limit)

    def search_missed_library(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """搜索漏报库"""
        return self._search_table('missed_report_library', query, limit)

    def search_false_alarm_library(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """搜索误报库"""
        return self._search_table('false_alarm_library', query, limit)

    def _search_table(self, table_name: str, query: str, limit: int) -> List[Dict[str, Any]]:
        """通用表搜索"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute(f'''
                SELECT * FROM {table_name}
                WHERE description LIKE ? OR status LIKE ? OR file_name LIKE ?
                ORDER BY created_at DESC
                LIMIT ?
            ''', (f'%{query}%', f'%{query}%', f'%{query}%', limit))

            results = []
            for row in cursor.fetchall():
                results.append(dict(row))

            conn.close()
            return results
        except Exception as e:
            if self.logger:
                self.logger.error(f"搜索{table_name}失败: {e}")
            return []

    def search_all_libraries(self, query: str, limit: int = 5, library_type: str = None) -> Dict[str, List[Dict[str, Any]]]:
        """搜索所有库"""
        if library_type and library_type != 'all':
            if library_type == 'fault_library':
                return {'fault_library': self.search_fault_library(query, limit)}
            elif library_type == 'missed_report_library':
                return {'missed_report_library': self.search_missed_library(query, limit)}
            elif library_type == 'false_alarm_library':
                return {'false_alarm_library': self.search_false_alarm_library(query, limit)}
        
        return {
            'fault_library': self.search_fault_library(query, limit),
            'missed_report_library': self.search_missed_library(query, limit),
            'false_alarm_library': self.search_false_alarm_library(query, limit)
        }

    def web_search(self, query: str) -> Dict[str, Any]:
        """互联网搜索（模拟）"""
        return {
            'success': False,
            'message': '互联网搜索功能暂未实现',
            'query': query
        }