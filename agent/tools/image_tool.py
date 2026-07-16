#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像工具

裁剪图像指定坐标范围内的内容，然后放大这部分内容。
支持将裁剪后的图像输入到模型中进行分析。
"""

import os
import cv2
import numpy as np
import base64
from typing import Dict, Any, Optional


class ImageTool:
    """图像工具"""

    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger

    def crop_and_zoom(self, image_path: str, x1: int, y1: int, x2: int, y2: int,
                      zoom_factor: int = 2) -> Dict[str, Any]:
        """裁剪并放大图像指定区域

        Args:
            image_path: 原始图像路径
            x1, y1: 裁剪区域左上角坐标（1000*1000坐标系）
            x2, y2: 裁剪区域右下角坐标（1000*1000坐标系）
            zoom_factor: 放大倍数

        Returns:
            处理结果，包含裁剪后图像的base64编码
        """
        try:
            if self.logger:
                self.logger.info(f"===== 开始裁剪放大 =====")
                self.logger.info(f"图像路径: {image_path}")
                self.logger.info(f"输入坐标(1000x1000坐标系): x1={x1}, y1={y1}, x2={x2}, y2={y2}")
                self.logger.info(f"放大倍数: {zoom_factor}")

            if not os.path.exists(image_path):
                if self.logger:
                    self.logger.error(f"图像文件不存在: {image_path}")
                return {'success': False, 'error': '图像文件不存在'}

            img = cv2.imread(image_path)
            if img is None:
                if self.logger:
                    self.logger.error(f"无法读取图像文件: {image_path}")
                return {'success': False, 'error': '无法读取图像文件'}

            height, width = img.shape[:2]
            
            if self.logger:
                self.logger.info(f"图像真实尺寸: width={width}, height={height}")

            model_width, model_height = 1000, 1000
            
            scale_x = width / model_width
            scale_y = height / model_height
            
            if self.logger:
                self.logger.info(f"坐标缩放因子: scale_x={scale_x:.4f}, scale_y={scale_y:.4f}")
            
            original_x1, original_y1, original_x2, original_y2 = x1, y1, x2, y2
            
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)

            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            if self.logger:
                self.logger.info(f"转换后的真实坐标: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
                self.logger.info(f"裁剪区域大小: {x2-x1} x {y2-y1}")

            if x2 <= x1 or y2 <= y1:
                if self.logger:
                    self.logger.error(f"无效的裁剪区域: x2-x1={x2-x1}, y2-y1={y2-y1}")
                return {'success': False, 'error': '无效的裁剪区域'}

            cropped = img[y1:y2, x1:x2]

            if self.logger:
                self.logger.info(f"裁剪后图像尺寸: {cropped.shape[1]} x {cropped.shape[0]}")

            new_height = cropped.shape[0] * zoom_factor
            new_width = cropped.shape[1] * zoom_factor
            zoomed = cv2.resize(cropped, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

            _, buffer = cv2.imencode('.jpg', zoomed)
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            if self.logger:
                self.logger.info(f"放大后图像尺寸: {new_width} x {new_height}")
                self.logger.info(f"裁剪放大完成")

            return {
                'success': True,
                'original_size': {'width': width, 'height': height},
                'model_coordinates': {'x1': original_x1, 'y1': original_y1, 'x2': original_x2, 'y2': original_y2},
                'real_coordinates': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2},
                'scale_factor': {'scale_x': scale_x, 'scale_y': scale_y},
                'crop_region': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2},
                'cropped_size': {'width': cropped.shape[1], 'height': cropped.shape[0]},
                'zoomed_size': {'width': new_width, 'height': new_height},
                'zoom_factor': zoom_factor,
                'image_base64': img_base64
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"图像裁剪放大失败: {e}", exc_info=True)
            return {'success': False, 'error': str(e)}