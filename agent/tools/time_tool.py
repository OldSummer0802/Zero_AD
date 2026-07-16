#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时间日期工具

提供获取当前时间和日期的功能：
- 获取当前的年、月、日
- 获取格式化日期，如"2026年7月1日"
- 获取当前的时、分、秒
- 获取格式化时间，如"17时29分30秒"
"""

import datetime
from typing import Dict, Any


class TimeTool:
    """时间日期工具"""

    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger

    def get_current_time(self) -> Dict[str, Any]:
        """获取当前时间的详细信息

        Returns:
            包含年、月、日、时、分、秒及格式化日期时间的字典
        """
        now = datetime.datetime.now()

        return {
            'success': True,
            'year': now.year,
            'month': now.month,
            'day': now.day,
            'hour': now.hour,
            'minute': now.minute,
            'second': now.second,
            'weekday': now.isoweekday(),
            'weekday_name': ['周一', '周二', '周三', '周四', '周五', '周六', '周日'][now.isoweekday() - 1],
            'date_formatted': f"{now.year}年{now.month}月{now.day}日",
            'time_formatted': f"{now.hour}时{now.minute}分{now.second}秒",
            'datetime_formatted': f"{now.year}年{now.month}月{now.day}日 {now.hour}时{now.minute}分{now.second}秒",
            'iso_format': now.isoformat(),
        }

    def get_year(self) -> Dict[str, Any]:
        """获取当前年份"""
        return {
            'success': True,
            'year': datetime.datetime.now().year,
        }

    def get_month(self) -> Dict[str, Any]:
        """获取当前月份"""
        return {
            'success': True,
            'month': datetime.datetime.now().month,
        }

    def get_day(self) -> Dict[str, Any]:
        """获取当前日期（几号）"""
        return {
            'success': True,
            'day': datetime.datetime.now().day,
        }

    def get_hour(self) -> Dict[str, Any]:
        """获取当前小时"""
        return {
            'success': True,
            'hour': datetime.datetime.now().hour,
        }

    def get_minute(self) -> Dict[str, Any]:
        """获取当前分钟"""
        return {
            'success': True,
            'minute': datetime.datetime.now().minute,
        }

    def get_second(self) -> Dict[str, Any]:
        """获取当前秒数"""
        return {
            'success': True,
            'second': datetime.datetime.now().second,
        }

    def get_date(self) -> Dict[str, Any]:
        """获取格式化日期"""
        now = datetime.datetime.now()
        return {
            'success': True,
            'date': f"{now.year}年{now.month}月{now.day}日",
            'year': now.year,
            'month': now.month,
            'day': now.day,
        }

    def get_time(self) -> Dict[str, Any]:
        """获取格式化时间"""
        now = datetime.datetime.now()
        return {
            'success': True,
            'time': f"{now.hour}时{now.minute}分{now.second}秒",
            'hour': now.hour,
            'minute': now.minute,
            'second': now.second,
        }
