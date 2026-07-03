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
            x1, y1: 裁剪区域左上角坐标
            x2, y2: 裁剪区域右下角坐标
            zoom_factor: 放大倍数

        Returns:
            处理结果，包含裁剪后图像的base64编码
        """
        try:
            if not os.path.exists(image_path):
                return {'success': False, 'error': '图像文件不存在'}

            img = cv2.imread(image_path)
            if img is None:
                return {'success': False, 'error': '无法读取图像文件'}

            height, width = img.shape[:2]

            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                return {'success': False, 'error': '无效的裁剪区域'}

            cropped = img[y1:y2, x1:x2]

            new_height = cropped.shape[0] * zoom_factor
            new_width = cropped.shape[1] * zoom_factor
            zoomed = cv2.resize(cropped, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

            _, buffer = cv2.imencode('.jpg', zoomed)
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            return {
                'success': True,
                'original_size': {'width': width, 'height': height},
                'crop_region': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2},
                'cropped_size': {'width': cropped.shape[1], 'height': cropped.shape[0]},
                'zoomed_size': {'width': new_width, 'height': new_height},
                'zoom_factor': zoom_factor,
                'image_base64': img_base64
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"图像裁剪放大失败: {e}")
            return {'success': False, 'error': str(e)}