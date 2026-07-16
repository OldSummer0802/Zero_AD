#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
技能管理器
统一加载、注册、调度代码式和MD式技能，对外提供一致的调用接口
"""

import os
import importlib
from typing import Dict, List, Optional, Any
from .base_skill import BaseSkill


class SkillManager:
    def __init__(
        self, config=None, logger=None, tool_executor=None, body=None, openai_tools=None
    ):
        self.config = config
        self.logger = logger
        self.tool_executor = tool_executor
        self.body = body
        self.openai_tools = openai_tools or []

        self.skills: Dict[str, BaseSkill] = {}
        self.skills_dir = os.path.dirname(os.path.abspath(__file__))

        self._load_code_skills()
        self._load_markdown_skills()

        if self.logger:
            self.logger.info(f"技能管理器初始化完成，共加载 {len(self.skills)} 个技能")
            for name in self.skills:
                self.logger.info(
                    f"  - 已加载技能: {name} v{self.skills[name].skill_version}"
                )

    # 加载代码技能
    def _load_code_skills(self):
        code_dir = os.path.join(self.skills_dir, "code_skills")
        if not os.path.exists(code_dir):
            os.makedirs(code_dir, exist_ok=True)
            return

        module_prefix = "agent.skills.code_skills"

        for filename in os.listdir(code_dir):
            if not filename.endswith(".py") or filename.startswith("_"):
                continue
            module_name = filename[:-3]
            if module_name == "__init__":
                continue
            # 通过反射机制加载对应的技能模块
            try:
                full_module_name = f"{module_prefix}.{module_name}"
                module = importlib.import_module(full_module_name)
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if (
                        isinstance(attr, type)
                        and issubclass(attr, BaseSkill)
                        and attr != BaseSkill
                    ):
                        skill_instance = attr(
                            config=self.config,
                            logger=self.logger,
                            tool_executor=self.tool_executor,
                            body=self.body,
                            openai_tools=self.openai_tools,
                        )
                        self.register_skill(skill_instance)
            except Exception as e:
                if self.logger:
                    self.logger.error(f"加载代码技能 {module_name} 失败: {e}")

    # 加载markdown技能
    def _load_markdown_skills(self):
        md_dir = os.path.join(self.skills_dir, "markdown_skills")
        if not os.path.exists(md_dir):
            os.makedirs(md_dir, exist_ok=True)
            return

        try:
            from .markdown_skills.md_skill_base import MdSkillBase

            for item in os.listdir(md_dir):
                item_path = os.path.join(md_dir, item)
                if not os.path.isdir(item_path) or item.startswith("_"):
                    continue
                md_file = os.path.join(item_path, "skill.md")
                if not os.path.exists(md_file):
                    continue

                try:

                    class DynamicMdSkill(MdSkillBase):
                        md_file_path = md_file

                    skill_instance = DynamicMdSkill(
                        config=self.config,
                        logger=self.logger,
                        tool_executor=self.tool_executor,
                        body=self.body,
                        openai_tools=self.openai_tools,
                    )
                    self.register_skill(skill_instance)
                except Exception as e:
                    if self.logger:
                        self.logger.error(f"加载MD技能 {item} 失败: {e}")
        except ImportError:
            if self.logger:
                self.logger.info("MdSkillBase 未找到，跳过MD技能加载")

    # 注册技能
    def register_skill(self, skill: BaseSkill):
        if skill.skill_name in self.skills:
            if self.logger:
                self.logger.warning(f"技能 {skill.skill_name} 已存在，将被覆盖")
        self.skills[skill.skill_name] = skill

    # 获取技能
    def get_skill(self, skill_name: str) -> Optional[BaseSkill]:
        return self.skills.get(skill_name)

    # 执行技能
    def execute_skill(self, skill_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        skill = self.get_skill(skill_name)
        if not skill:
            return {
                "success": False,
                "message": f"不存在的技能: {skill_name}",
                "data": None,
            }
        return skill.execute(params)

    # 返回当前的技能列表
    def list_skills(self) -> List[Dict]:
        return [
            {
                "name": s.skill_name,
                "display_name": s.skill_display_name,
                "description": s.skill_description,
                "keywords": s.skill_keywords,
                "version": s.skill_version,
            }
            for s in self.skills.values()
        ]

    # 将技能转换为工具调用的格式
    def get_skills_as_tools(self) -> List[Dict]:
        tools = []
        for skill in self.skills.values():
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": skill.skill_name,
                        "description": skill.skill_description,
                        "parameters": skill.skill_params,
                    },
                }
            )
        return tools

    # 匹配技能
    def match_skill_by_keyword(self, query: str) -> Optional[str]:
        for skill in self.skills.values():
            for kw in skill.skill_keywords:
                if kw in query:
                    return skill.skill_name
        return None
