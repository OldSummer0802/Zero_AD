#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
计算器工具

进行数字、表达式等的数学计算。
支持基本算术运算、科学计算、矩阵运算等。
"""

import math
import re
import json
from typing import Any, Dict


class CalculatorTool:
    """计算器工具"""

    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger
        self._init_numpy()

    def _init_numpy(self):
        """初始化numpy模块"""
        try:
            import numpy as np
            self.np = np
            self.has_numpy = True
        except ImportError:
            self.np = None
            self.has_numpy = False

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

            if self.has_numpy:
                allowed_funcs.update({
                    'array': self.np.array,
                    'matrix': self.np.matrix,
                    'matmul': self.np.matmul,
                    'dot': self.np.dot,
                    'inv': self.np.linalg.inv,
                    'det': self.np.linalg.det,
                    'transpose': self.np.transpose,
                    'T': self.np.transpose,
                    'sum': self.np.sum,
                    'mean': self.np.mean,
                    'var': self.np.var,
                    'std': self.np.std,
                    'max': self.np.max,
                    'min': self.np.min,
                    'argmax': self.np.argmax,
                    'argmin': self.np.argmin,
                    'reshape': self.np.reshape,
                    'flatten': self.np.ndarray.flatten,
                    'trace': self.np.trace,
                    'eig': self.np.linalg.eig,
                    'eigvals': self.np.linalg.eigvals,
                    'svd': self.np.linalg.svd,
                    'solve': self.np.linalg.solve,
                    'lstsq': self.np.linalg.lstsq,
                    'norm': self.np.linalg.norm,
                    'rank': self.np.linalg.matrix_rank,
                })

            result = eval(safe_expr, {"__builtins__": {}}, allowed_funcs)

            result_value = result
            result_type = type(result).__name__

            if self.has_numpy and isinstance(result, self.np.ndarray):
                result_value = result.tolist()
                result_type = f"numpy.ndarray {result.shape}"
            elif self.has_numpy and isinstance(result, self.np.matrix):
                result_value = result.tolist()
                result_type = f"numpy.matrix {result.shape}"

            return {
                'success': True,
                'expression': expression,
                'result': result_value,
                'type': result_type,
                'has_numpy': self.has_numpy,
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"计算失败: {e}")
            return {
                'success': False,
                'expression': expression,
                'error': str(e),
                'has_numpy': self.has_numpy,
            }

    def matrix_multiply(self, matrix_a: list, matrix_b: list) -> Dict[str, Any]:
        """矩阵乘法

        Args:
            matrix_a: 第一个矩阵，二维列表
            matrix_b: 第二个矩阵，二维列表

        Returns:
            矩阵乘法结果
        """
        try:
            if not self.has_numpy:
                return {
                    'success': False,
                    'error': 'numpy模块未安装，无法进行矩阵运算',
                }

            a = self.np.array(matrix_a)
            b = self.np.array(matrix_b)

            if a.ndim != 2 or b.ndim != 2:
                return {
                    'success': False,
                    'error': '矩阵必须是二维数组',
                }

            result = self.np.matmul(a, b)

            return {
                'success': True,
                'matrix_a': matrix_a,
                'matrix_b': matrix_b,
                'result': result.tolist(),
                'shape': result.shape,
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"矩阵乘法失败: {e}")
            return {
                'success': False,
                'error': str(e),
            }

    def matrix_inverse(self, matrix: list) -> Dict[str, Any]:
        """矩阵求逆

        Args:
            matrix: 要反转的矩阵，二维列表

        Returns:
            矩阵求逆结果
        """
        try:
            if not self.has_numpy:
                return {
                    'success': False,
                    'error': 'numpy模块未安装，无法进行矩阵运算',
                }

            mat = self.np.array(matrix)

            if mat.ndim != 2:
                return {
                    'success': False,
                    'error': '矩阵必须是二维数组',
                }

            if mat.shape[0] != mat.shape[1]:
                return {
                    'success': False,
                    'error': '矩阵必须是方阵才能求逆',
                }

            result = self.np.linalg.inv(mat)

            return {
                'success': True,
                'matrix': matrix,
                'result': result.tolist(),
                'shape': result.shape,
            }

        except self.np.linalg.LinAlgError:
            return {
                'success': False,
                'error': '矩阵奇异，无法求逆',
            }
        except Exception as e:
            if self.logger:
                self.logger.error(f"矩阵求逆失败: {e}")
            return {
                'success': False,
                'error': str(e),
            }

    def matrix_determinant(self, matrix: list) -> Dict[str, Any]:
        """计算矩阵行列式

        Args:
            matrix: 矩阵，二维列表

        Returns:
            行列式值
        """
        try:
            if not self.has_numpy:
                return {
                    'success': False,
                    'error': 'numpy模块未安装，无法进行矩阵运算',
                }

            mat = self.np.array(matrix)

            if mat.ndim != 2:
                return {
                    'success': False,
                    'error': '矩阵必须是二维数组',
                }

            if mat.shape[0] != mat.shape[1]:
                return {
                    'success': False,
                    'error': '矩阵必须是方阵才能计算行列式',
                }

            result = self.np.linalg.det(mat)

            return {
                'success': True,
                'matrix': matrix,
                'result': float(result),
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"计算行列式失败: {e}")
            return {
                'success': False,
                'error': str(e),
            }

    def _sanitize_expression(self, expression: str) -> str:
        """清理表达式，防止安全问题"""
        allowed_chars = re.compile(r'[^0-9+\-*/().,a-zA-Z\s\[\]^]')
        cleaned = allowed_chars.sub('', expression)

        cleaned = cleaned.replace('^', '**')

        return cleaned
