#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
计算器工具

进行数字、表达式等的数学计算。
支持基本算术运算、科学计算等。
"""

import math
import re
from typing import Any, Dict


class CalculatorTool:
    """计算器工具"""

    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger

    def calculate(self, expression: str) -> Dict[str, Any]:
        """计算数学表达式

        Args:
            expression: 数学表达式，如 "2 + 3 * 4" 或 "sin(30)"

        Returns:
            计算结果
        """
        try:
            safe_expr = self._sanitize_expression(expression)

            allowed_funcs = {
                'abs': abs,
                'round': round,
                'ceil': math.ceil,
                'floor': math.floor,
                'sqrt': math.sqrt,
                'pow': pow,
                'sin': math.sin,
                'cos': math.cos,
                'tan': math.tan,
                'asin': math.asin,
                'acos': math.acos,
                'atan': math.atan,
                'log': math.log,
                'log10': math.log10,
                'exp': math.exp,
                'pi': math.pi,
                'e': math.e
            }

            result = eval(safe_expr, {"__builtins__": {}}, allowed_funcs)

            return {
                'success': True,
                'expression': expression,
                'result': result,
                'type': type(result).__name__
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"计算失败: {e}")
            return {
                'success': False,
                'expression': expression,
                'error': str(e)
            }

    def _sanitize_expression(self, expression: str) -> str:
        """清理表达式，防止安全问题"""
        allowed_chars = re.compile(r'[^0-9+\-*/().,a-zA-Z\s]')
        cleaned = allowed_chars.sub('', expression)

        return cleaned