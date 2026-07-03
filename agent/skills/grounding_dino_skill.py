#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grounding DINO检测技能

调用系统中的Grounding DINO检测方法进行故障检测。
"""

import os
import json
from typing import List, Dict, Any
from service.groundingdino_service import GroundingDinoService


class GroundingDinoSkill:
    """Grounding DINO检测技能"""

    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger
        self.grounding_service = None

    def _get_service(self):
        """获取Grounding DINO服务实例"""
        if self.grounding_service is None:
            self.grounding_service = GroundingDinoService(config=self.config, logger=self.logger)
        return self.grounding_service

    def detect(self, image_paths: List[str], description: str = "") -> Dict[str, Any]:
        """执行Grounding DINO检测

        Args:
            image_paths: 待检测图像路径列表
            description: 故障描述文本

        Returns:
            检测结果
        """
        try:
            service = self._get_service()

            results = []
            for image_path in image_paths:
                if os.path.exists(image_path):
                    result = service.detect(image_path, description)
                    results.append({
                        'file_name': os.path.basename(image_path),
                        'status': '异常' if result.get('is_abnormal') else '正常',
                        'confidence': result.get('confidence', 0),
                        'bboxes': result.get('bboxes', []),
                        'description': result.get('description', '')
                    })
                else:
                    results.append({
                        'file_name': os.path.basename(image_path),
                        'status': '错误',
                        'confidence': 0,
                        'bboxes': [],
                        'description': '文件不存在'
                    })

            return {
                'success': True,
                'method': 'grounding_dino',
                'results': results,
                'total_count': len(results),
                'abnormal_count': sum(1 for r in results if r['status'] == '异常'),
                'description': description
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"Grounding DINO检测失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'method': 'grounding_dino'
            }