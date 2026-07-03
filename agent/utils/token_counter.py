#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Token计数器 - 使用Qwen官方分词器精确计算token数
"""

import os
import json
from typing import Optional, Dict, Any, List


class TokenCounter:
    """Token计数器"""

    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger
        self.tokenizer = None
        self._init_tokenizer()

    def _init_tokenizer(self):
        """初始化分词器"""
        try:
            from transformers import AutoTokenizer
            tokenizer_name = getattr(self.config, 'AGENT_TOKENIZER_NAME', 'Qwen/Qwen3-VL-4B-Instruct')
            
            cache_dir = os.path.join(
                getattr(self.config, 'BASE_DIR', '.'),
                'models', 'tokenizer'
            )
            os.makedirs(cache_dir, exist_ok=True)

            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_name,
                cache_dir=cache_dir,
                trust_remote_code=True
            )
            
            if self.logger:
                self.logger.info(f"Tokenizer初始化成功: {tokenizer_name}")
                
        except Exception as e:
            if self.logger:
                self.logger.error(f"Tokenizer初始化失败: {e}")

    def count_text(self, text: str) -> int:
        """计算文本的token数
        
        Args:
            text: 要计算的文本
            
        Returns:
            token数量
        """
        if not text:
            return 0
            
        if self.tokenizer:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        
        return self._estimate_tokens(text)

    def count_message(self, message: Dict[str, Any]) -> int:
        """计算消息的token数（支持多模态消息）
        
        Args:
            message: OpenAI格式的消息字典
            
        Returns:
            token数量
        """
        content = message.get('content', '')
        if isinstance(content, str):
            return self.count_text(content) + 3
            
        if isinstance(content, list):
            total = 3
            for item in content:
                if item.get('type') == 'text':
                    total += self.count_text(item.get('text', ''))
                elif item.get('type') == 'image_url':
                    total += 85
            
            return total
        
        return 0

    def count_messages(self, messages: List[Dict[str, Any]]) -> int:
        """计算消息列表的token数
        
        Args:
            messages: 消息列表
            
        Returns:
            token数量
        """
        total = 0
        for msg in messages:
            total += self.count_message(msg)
        
        total += 3
        return total

    def count_memory(self, user_message: str, ai_response: str, 
                    user_files: List[str] = None) -> int:
        """计算一次对话记忆的token数
        
        Args:
            user_message: 用户消息
            ai_response: AI响应
            user_files: 用户上传的文件列表
            
        Returns:
            token数量
        """
        total = self.count_text(user_message) + self.count_text(ai_response)
        
        if user_files:
            total += len(user_files) * 85
        
        return total

    def _estimate_tokens(self, text: str) -> int:
        """兜底估算token数（当分词器不可用时）
        
        Args:
            text: 要计算的文本
            
        Returns:
            估算的token数量
        """
        if not text:
            return 0
            
        return max(1, int(len(text) / 1.5))

    def get_max_context_length(self) -> int:
        """获取模型最大上下文长度"""
        if self.tokenizer and hasattr(self.tokenizer, 'model_max_length'):
            return self.tokenizer.model_max_length
            
        return 8192
