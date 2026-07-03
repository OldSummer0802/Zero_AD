#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Patchcore检测技能

调用系统中的Patchcore检测方法进行故障检测。
"""

import os
import json
from typing import List, Dict, Any
from service.patchcore_service import PatchcoreService


class PatchcoreDetectionSkill:
    """Patchcore检测技能"""

    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger
        self.patchcore_service = None

    def _get_service(self):
        """获取Patchcore服务实例"""
        if self.patchcore_service is None:
            self.patchcore_service = PatchcoreService(config=self.config, logger=self.logger)
        return self.patchcore_service

    def detect(self, image_paths: List[str], positive_paths: List[str] = None) -> Dict[str, Any]:
        """执行Patchcore检测

        Args:
            image_paths: 待检测图像路径列表
            positive_paths: 正样本图像路径列表

        Returns:
            检测结果
        """
        try:
            service = self._get_service()

            if positive_paths and len(positive_paths) > 0:
                service.train(positive_paths)

            results = []
            for image_path in image_paths:
                if os.path.exists(image_path):
                    result = service.detect(image_path)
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
                'method': 'patchcore',
                'results': results,
                'total_count': len(results),
                'abnormal_count': sum(1 for r in results if r['status'] == '异常')
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"Patchcore检测失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'method': 'patchcore'
            }