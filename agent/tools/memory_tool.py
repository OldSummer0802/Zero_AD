#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
记忆工具

提供长期记忆的存储和管理功能：
- 存储用户要求记忆的信息
- 从短期记忆中提取关键信息到长期记忆
- 搜索长期记忆
"""

import json
from datetime import datetime
from typing import List, Dict, Any


class MemoryTool:
    """记忆工具"""

    def __init__(self, config, memory_manager=None, logger=None):
        self.config = config
        self.memory_manager = memory_manager
        self.logger = logger

    def save_memory(self, content: str, memory_type: str = 'unstructured',
                    priority: str = 'high', tags: List[str] = None) -> Dict[str, Any]:
        """保存长期记忆

        Args:
            content: 记忆内容
            memory_type: 记忆类型 'structured' 或 'unstructured'
            priority: 优先级 'high', 'medium', 'low'
            tags: 标签列表

        Returns:
            保存结果
        """
        try:
            if not self.memory_manager:
                return {"success": False, "message": "记忆管理器未初始化"}

            self.memory_manager.add_long_term_memory(content, memory_type, priority, tags or [])

            if self.logger:
                self.logger.info(f"长期记忆保存成功: {content[:50]}...")

            return {
                "success": True,
                "message": "记忆已保存",
                "content": content,
                "memory_type": memory_type,
                "priority": priority,
                "tags": tags or [],
                "timestamp": datetime.now().isoformat()
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"保存长期记忆失败: {e}")
            return {"success": False, "message": f"保存失败: {str(e)}"}

    def save_structured_memory(self, key: str, value: str,
                              priority: str = 'high', tags: List[str] = None) -> Dict[str, Any]:
        """保存结构化记忆

        Args:
            key: 键名
            value: 键值
            priority: 优先级
            tags: 标签列表

        Returns:
            保存结果
        """
        content = json.dumps({"key": key, "value": value})
        return self.save_memory(content, 'structured', priority, tags)

    def extract_and_save(self, content: str) -> Dict[str, Any]:
        """从内容中提取关键信息并保存到长期记忆

        Args:
            content: 需要提取信息的文本内容

        Returns:
            提取和保存结果
        """
        try:
            if not self.memory_manager:
                return {"success": False, "message": "记忆管理器未初始化"}

            summary, key_points = self._extract_key_information(content)

            results = []

            if summary:
                result = self.memory_manager.add_long_term_memory(
                    summary, 'unstructured', 'medium', ['extracted']
                )
                results.append({"type": "unstructured", "success": result, "content": summary})

            if key_points:
                for point in key_points:
                    content_json = json.dumps({
                        'key': point.get('key', 'unknown'),
                        'value': point.get('value', '')
                    })
                    result = self.memory_manager.add_long_term_memory(
                        content_json, 'structured', 'medium', ['extracted']
                    )
                    results.append({"type": "structured", "success": result, "key": point.get('key')})

            if self.logger:
                self.logger.info(f"从内容中提取并保存了 {len(results)} 条记忆")

            return {
                "success": True,
                "message": f"已提取并保存 {len(results)} 条记忆",
                "summary": summary,
                "key_points": key_points,
                "results": results,
                "timestamp": datetime.now().isoformat()
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"提取并保存记忆失败: {e}")
            return {"success": False, "message": f"提取失败: {str(e)}"}

    def _extract_key_information(self, content: str) -> tuple:
        """调用Qwen-VL从内容中提取关键信息"""
        import requests

        try:
            base_url = f"http://{self.config.QWEN_VL_HOST}:{self.config.QWEN_VL_PORT}/v1"

            prompt = f"""请从以下文本中提取关键信息：

文本内容：
{content}

请完成以下任务：
1. 生成一段简洁的摘要（不超过100字），概括主要内容
2. 提取关键信息点（结构化数据），包括：
   - 用户偏好设置
   - 使用的检测参数
   - 关注的缺陷类型
   - 重要的检测结论
   - 其他关键信息

请按以下格式输出：
【摘要】
...

【关键信息】
- 键1: 值1
- 键2: 值2
"""

            response = requests.post(
                f"{base_url}/chat/completions",
                json={
                    "model": "qwen3-vl",
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": prompt}]}
                    ],
                    "max_tokens": 512,
                    "temperature": 0.3,
                },
                timeout=getattr(self.config, "AGENT_MODEL_TIMEOUT", 120),
            )

            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                return self._parse_extracted_content(content)

        except Exception as e:
            if self.logger:
                self.logger.error(f"调用Qwen-VL提取关键信息失败: {e}")

        return self._fallback_extract(content)

    def _parse_extracted_content(self, content: str) -> tuple:
        """解析提取的内容"""
        summary = ""
        key_points = []

        try:
            lines = content.split("\n")
            in_summary = False
            in_key_points = False

            for line in lines:
                if "【摘要】" in line:
                    in_summary = True
                    in_key_points = False
                    continue
                if "【关键信息】" in line:
                    in_summary = False
                    in_key_points = True
                    continue

                if in_summary:
                    summary += line.strip() + "\n"
                elif in_key_points and line.strip().startswith("-"):
                    parts = line.strip()[1:].split(":", 1)
                    if len(parts) == 2:
                        key_points.append(
                            {"key": parts[0].strip(), "value": parts[1].strip()}
                        )
        except Exception:
            summary = content

        return summary.strip(), key_points

    def _fallback_extract(self, content: str) -> tuple:
        """兜底提取（关键词提取）"""
        keywords = ["检测", "分析", "异常", "故障", "缺陷", "阈值", "参数", "设置", "偏好"]
        key_points = []

        for keyword in keywords:
            if keyword in content:
                key_points.append({"key": f"包含关键词", "value": keyword})

        return content[:100] + "...", key_points

    def search_memory(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """搜索长期记忆

        Args:
            query: 搜索关键词
            limit: 返回数量限制

        Returns:
            搜索结果
        """
        try:
            if not self.memory_manager:
                return {"success": False, "message": "记忆管理器未初始化"}

            results = self.memory_manager.search_long_term_memory(query, limit)

            if self.logger:
                self.logger.info(f"长期记忆搜索完成，找到 {len(results)} 条相关记忆")

            return {
                "success": True,
                "query": query,
                "results": results,
                "total": len(results)
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"搜索长期记忆失败: {e}")
            return {"success": False, "message": f"搜索失败: {str(e)}"}

    def compress_and_save(self) -> Dict[str, Any]:
        """压缩短期记忆并保存到长期记忆

        Returns:
            压缩和保存结果
        """
        try:
            if not self.memory_manager:
                return {"success": False, "message": "记忆管理器未初始化"}

            result = self.memory_manager.compress_short_term_memory()

            if result.get('success'):
                if self.logger:
                    self.logger.info("短期记忆压缩完成，已自动保存到长期记忆")

                return {
                    "success": True,
                    "message": "短期记忆已压缩并保存到长期记忆",
                    "summary": result.get('summary'),
                    "key_points": result.get('key_points'),
                    "old_token_count": result.get('old_token_count'),
                    "new_token_count": result.get('new_token_count'),
                    "timestamp": datetime.now().isoformat()
                }
            else:
                return {
                    "success": False,
                    "message": result.get('reason', '压缩失败')
                }

        except Exception as e:
            if self.logger:
                self.logger.error(f"压缩并保存记忆失败: {e}")
            return {"success": False, "message": f"压缩失败: {str(e)}"}
