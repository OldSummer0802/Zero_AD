#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具格式转换模块

将配置文件中定义的工具列表，转换为 OpenAI Function Call 标准格式
"""

from typing import List, Dict


# 将配置文件中定义的工具列表，转换为 OpenAI Function Call 标准格式
def convert_tools_to_openai_format(tools: List[Dict]) -> list:
    """
    将配置文件中定义的工具列表，转换为 OpenAI Function Call 标准格式

    Args:
        tools: 配置文件中的工具列表，每个工具包含 name, description, parameters

    Returns:
        OpenAI tools 格式列表
    """
    openai_tools = []
    for tool in tools:
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {}),
                },
            }
        )
    return openai_tools
