#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内容生成服务模块

本模块提供内容生成和管理服务，用于在故障检测过程中向用户展示各类趣味内容，
提升用户等待体验。支持笑话、历史故事、成语典故、名言警句、历史人物等多种内容类型。

三级内容获取策略：
    1. 数据库优先：优先从数据库中按顺序获取已有的内容，保证内容质量和稳定性
    2. Qwen-VL 生成兜底：当数据库中没有可用内容时，调用 Qwen-VL 大模型实时生成
    3. 静态文本最后兜底：当数据库和 Qwen-VL 都不可用时，返回预设的静态提示文本

内容去重机制：
    - last_ids：记录每种内容类型上次获取的内容 ID，用于按顺序遍历
    - used_ids：记录当前会话中已使用过的内容 ID 集合，避免重复
    - 当所有内容都使用过后，清空 used_ids 重新开始循环

支持的内容类型：
    - joke: 笑话
    - story: 历史典故/小故事
    - idiom: 成语典故
    - quote: 名言警句
    - figure: 历史人物介绍
"""

import random
import logging
from typing import Optional


class ContentService:
    """内容生成服务类

    管理各类趣味内容的获取和生成，采用三级策略确保内容的可用性：
    数据库优先 -> Qwen-VL 生成兜底 -> 静态文本最后兜底

    内容去重机制说明：
        last_ids 字典：记录每种内容类型最后一次获取的内容 ID，用于顺序遍历
        used_ids 字典：记录每种内容类型在当前会话中已使用过的 ID 集合
        每次调用 get_content 时：
        1. 从 last_ids 指定的位置开始，向后查找未使用过的内容
        2. 如果找到，更新 last_ids 并将 ID 加入 used_ids
        3. 如果遍历完所有内容都已使用，清空 used_ids 重新开始

    属性：
        database: 数据库管理器对象，用于存取内容数据
        config: 系统配置对象
        logger: 日志记录器对象
        qwen_vl: Qwen-VL 服务实例（延迟初始化）
        content_types: 支持的内容类型列表
        last_ids: 各类型上次获取的内容 ID（用于顺序遍历）
        used_ids: 各类型已使用的内容 ID 集合（用于去重）
    """

    def __init__(self, database, config=None, logger=None):
        """初始化内容服务

        Args:
            database: 数据库管理器对象，需提供以下方法：
                - get_content_count(content_type): 获取指定类型的内容数量
                - get_next_content(content_type, last_id): 获取下一条内容
                - insert_content(content_type, content): 插入新内容
            config: 配置对象
            logger: 日志对象
        """
        self.database = database
        self.config = config
        self.logger = logger
        self.qwen_vl = None
        # 延迟初始化 Qwen-VL 服务（避免不需要时占用资源）
        self._init_qwen_vl()
        
        # 支持的内容类型
        self.content_types = ["joke", "story", "idiom", "quote", "figure"]
        # last_ids: 记录每种类型最后获取的内容ID，用于顺序遍历
        self.last_ids = {ct: 0 for ct in self.content_types}
        # used_ids: 记录每种类型已使用的内容ID集合，用于去重
        self.used_ids = {ct: set() for ct in self.content_types}

    def _init_qwen_vl(self):
        """延迟初始化 Qwen-VL 服务

        在构造函数中调用，尝试初始化 Qwen-VL 服务。
        如果初始化失败（例如依赖缺失或服务不可用），则 qwen_vl 设为 None，
        后续将跳过 Qwen-VL 生成，直接使用静态文本兜底。

        采用延迟初始化模式是为了：
        1. 避免不必要的资源占用
        2. 即使 Qwen-VL 不可用，内容服务仍能正常工作
        """
        try:
            from .qwen_vl_service import QwenVLService

            if self.logger:
                self.logger.info(f"ContentService: 初始化Qwen-VL，config={self.config}, QWEN_VL_PORT={getattr(self.config, 'QWEN_VL_PORT', 'None')}")
            
            self.qwen_vl = QwenVLService(self.config, self.logger)
            
            if self.logger:
                self.logger.info(f"ContentService: Qwen-VL服务初始化成功，base_url={self.qwen_vl.base_url}")
        except Exception as e:
            if self.logger:
                self.logger.warning(f"ContentService: Qwen-VL服务初始化失败: {e}")
            self.qwen_vl = None

    def get_content(self, content_type: str = "joke") -> str:
        """获取一条内容（确保不重复）

        采用三级获取策略：
        1. 优先从数据库获取（保证内容质量和稳定性）
        2. 数据库无内容时调用 Qwen-VL 生成（动态生成新内容）
        3. Qwen-VL 也不可用时返回静态兜底文本（保证可用性）

        Args:
            content_type: 内容类型，可选值：
                - "joke": 笑话
                - "story": 历史典故/小故事
                - "idiom": 成语典故
                - "quote": 名言警句
                - "figure": 历史人物介绍
                如果类型不合法，则随机选择一种

        Returns:
            内容文本字符串
        """
        # 校验内容类型，不合法则随机选择
        if content_type not in self.content_types:
            content_type = random.choice(self.content_types)

        if self.logger:
            self.logger.info(f"ContentService: 获取内容，类型={content_type}")

        # 第一级：从数据库获取内容
        content = self._get_next_content(content_type)
        
        if content:
            if self.logger:
                self.logger.info(f"ContentService: 从数据库获取内容，ID={content['id']}")
            return content["content"]

        # 第二级：调用 Qwen-VL 生成内容
        if self.qwen_vl:
            if self.logger:
                self.logger.info(f"ContentService: 调用Qwen-VL生成内容，base_url={self.qwen_vl.base_url}")
            try:
                generated_content = self.qwen_vl.generate_content(content_type)
                if self.logger:
                    self.logger.info(f"ContentService: Qwen-VL返回: {generated_content[:100]}")
                # 检查生成是否成功
                if "生成失败" not in generated_content:
                    # 将生成的内容保存到数据库，供后续使用
                    new_id = self.database.insert_content(content_type, generated_content)
                    self.used_ids[content_type].add(new_id)
                    if self.logger:
                        self.logger.info(f"ContentService: 使用Qwen-VL生成内容，已保存到数据库")
                    return generated_content
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"ContentService: Qwen-VL生成失败: {e}")

        # 第三级：返回静态兜底内容
        return self._get_fallback_content(content_type)

    def _get_next_content(self, content_type: str) -> Optional[dict]:
        """按顺序获取下一条未使用的内容

        从数据库中按 ID 顺序获取下一条未在当前会话中使用过的内容。
        使用 last_ids 记录当前遍历位置，used_ids 记录已使用的内容。

        算法流程：
        1. 从 last_ids 指定的位置开始，向后查找下一条内容
        2. 如果该内容未被使用过，则返回它
        3. 如果已使用过，继续向后查找
        4. 如果遍历到末尾仍未找到，从头开始重新遍历
        5. 如果所有内容都已使用，清空 used_ids 并重新开始

        Args:
            content_type: 内容类型

        Returns:
            内容字典，包含 id 和 content 字段；如果数据库为空则返回 None
        """
        # 获取该类型的内容总数
        count = self.database.get_content_count(content_type)
        if count == 0:
            return None

        # 循环查找下一条未使用的内容（最多遍历 count 次）
        for _ in range(count):
            # 从 last_id 之后获取下一条内容
            content = self.database.get_next_content(content_type, self.last_ids[content_type])
            if content:
                # 检查该内容是否已被使用过
                if content["id"] not in self.used_ids[content_type]:
                    # 更新 last_ids 为当前内容ID
                    self.last_ids[content_type] = content["id"]
                    # 将ID加入已使用集合
                    self.used_ids[content_type].add(content["id"])
                    return content
                # 已使用过，更新位置继续查找
                self.last_ids[content_type] = content["id"]
            else:
                # 已到末尾，重置为0从头开始
                self.last_ids[content_type] = 0

        # 所有内容都已使用过，清空已使用集合，重新开始循环
        self.used_ids[content_type].clear()
        self.last_ids[content_type] = 0
        
        # 获取第一条内容作为新一轮的开始
        content = self.database.get_next_content(content_type, 0)
        if content:
            self.last_ids[content_type] = content["id"]
            self.used_ids[content_type].add(content["id"])
            return content
        
        return None

    def _get_fallback_content(self, content_type: str) -> str:
        """获取静态兜底内容

        当数据库和 Qwen-VL 都不可用时，返回预设的静态文本。
        这是最后一级兜底，确保服务始终能返回内容。

        Args:
            content_type: 内容类型

        Returns:
            兜底内容文本
        """
        # 各类型对应的兜底文本
        fallback_map = {
            "joke": "检测正在进行中，请稍候...",
            "story": "精彩内容即将呈现，请耐心等待...",
            "idiom": "智慧源于积累，正在为您搜索...",
            "quote": "名言警句正在加载中...",
            "figure": "历史人物介绍即将开始...",
        }
        return fallback_map.get(content_type, "正在加载内容，请稍候...")

    def reset_session(self):
        """重置会话状态，清空已使用内容记录

        当开始新的会话时调用，清空 last_ids 和 used_ids，
        让内容获取从第一条重新开始。
        """
        self.last_ids = {ct: 0 for ct in self.content_types}
        self.used_ids = {ct: set() for ct in self.content_types}
        if self.logger:
            self.logger.info("ContentService: 会话状态已重置")
