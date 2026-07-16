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
from ..base_skill import BaseSkill


class PatchcoreDetectionSkill(BaseSkill):
    skill_name = "patchcore_detect"
    skill_display_name = "Patchcore检测"
    skill_description = "调用Patchcore进行异常检测，支持Few-shot正样本学习"
    skill_keywords = ["patchcore", "异常检测", "缺陷检测"]
    skill_version = "1.0.0"
    required_tools = []

    skill_params = {
        "type": "object",
        "required": ["image_paths"],
        "properties": {
            "image_paths": {
                "type": "array",
                "description": "待检测图像路径列表"
            },
            "positive_paths": {
                "type": "array",
                "description": "正样本图像路径列表",
                "default": []
            }
        }
    }

    def __init__(self, config=None, logger=None, tool_executor=None, body=None, **kwargs):
        super().__init__(config, logger, tool_executor, body, **kwargs)
        self.patchcore_service = None

    def _get_service(self):
        if self.patchcore_service is None:
            self.patchcore_service = PatchcoreService(config=self.config, logger=self.logger)
        return self.patchcore_service

    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        image_paths = params["image_paths"]
        positive_paths = params.get("positive_paths", [])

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
            self._log(f"Patchcore检测失败: {e}", level="error")
            return {
                'success': False,
                'error': str(e),
                'method': 'patchcore'
            }