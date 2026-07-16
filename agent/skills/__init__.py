#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
技能模块 - 组合能力集合

智能体可按需使用的技能，由工具+业务逻辑组合而成：
- 批量检测报告生成：生成pdf/xlsx/txt/md等格式的报告
- patchcore检测：调用系统中的patchcore检测方法
- Grounding DINO检测：调用系统中的Grounding DINO检测方法
"""

from .base_skill import BaseSkill
from .skill_manager import SkillManager
from .code_skills.detection_report_skill import DetectionReportSkill
from .code_skills.patchcore_detection_skill import PatchcoreDetectionSkill
from .code_skills.grounding_dino_skill import GroundingDinoSkill

__all__ = [
    'BaseSkill',
    'SkillManager',
    'DetectionReportSkill',
    'PatchcoreDetectionSkill',
    'GroundingDinoSkill'
]