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
from ..base_skill import BaseSkill


class GroundingDinoSkill(BaseSkill):
    skill_name = "grounding_dino_detect"
    skill_display_name = "Grounding DINO检测"
    skill_description = "调用Grounding DINO进行故障检测"
    skill_keywords = ["grounding dino", "grounding检测", "物体检测"]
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
            "description": {
                "type": "string",
                "description": "故障描述文本",
                "default": ""
            }
        }
    }

    def __init__(self, config=None, logger=None, tool_executor=None, body=None, **kwargs):
        super().__init__(config, logger, tool_executor, body, **kwargs)
        self.grounding_service = None

    def _get_service(self):
        if self.grounding_service is None:
            self.grounding_service = GroundingDinoService(config=self.config, logger=self.logger)
        return self.grounding_service

    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        image_paths = params["image_paths"]
        description = params.get("description", "")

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
            self._log(f"Grounding DINO检测失败: {e}", level="error")
            return {
                'success': False,
                'error': str(e),
                'method': 'grounding_dino'
            }