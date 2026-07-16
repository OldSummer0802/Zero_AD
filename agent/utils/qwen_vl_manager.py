#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen-VL 服务管理器

负责Qwen-VL服务的探活、启动和状态管理：
- 服务探活：检查Qwen-VL服务是否正常运行
- 服务启动：如果服务未运行，通过scripts/start_qwenvl_vllm.sh脚本启动
- 模型信息缓存：获取并缓存模型配置信息
"""

import os
import time
import json
import subprocess
import requests
from typing import Dict, Any, Optional, Iterator, List


class QwenVLManager:
    """Qwen-VL服务管理器"""

    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger
        # 获取配置参数
        if config:
            self.host = config.QWEN_VL_HOST
            self.port = config.QWEN_VL_PORT
            self.timeout = config.QWEN_VL_TIMEOUT
            self.base_dir = config.BASE_DIR
        else:
            self.host = "localhost"
            self.port = 23333
            self.timeout = 10
            self.base_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
        # qwen-vl服务URL
        self.service_url = f"http://{self.host}:{self.port}/v1"
        self.model_info = None
        self._is_running = False

    # 检查Qwen-VL服务是否运行
    def is_service_running(self) -> bool:
        """检查Qwen-VL服务是否运行"""
        try:
            response = requests.get(f"{self.service_url}/models", timeout=self.timeout)
            self._is_running = response.status_code == 200
            return self._is_running
        except Exception:
            self._is_running = False
            return False

    # 获取模型信息
    def get_model_info(self) -> Optional[Dict[str, Any]]:
        """获取模型信息"""
        try:
            response = requests.get(f"{self.service_url}/models", timeout=self.timeout)
            if response.status_code == 200:
                result = response.json()
                self.model_info = result
                if self.logger:
                    self.logger.info(
                        f"Qwen-VL模型信息: {json.dumps(result, ensure_ascii=False)[:200]}"
                    )
                return result
        except Exception as e:
            if self.logger:
                self.logger.error(f"获取模型信息失败: {e}")
        return None

    # 获取模型最大上下文窗口大小
    def get_max_context_length(self) -> int:
        """获取模型最大上下文窗口大小"""
        if not self.model_info:
            self.get_model_info()

        if self.model_info and "data" in self.model_info:
            for model in self.model_info["data"]:
                if "qwen" in model.get("id", "").lower():
                    return model.get(
                        "max_model_len", model.get("max_context_length", 8192)
                    )

        return 8192

    # 调用qwen-vl启动脚本启动服务
    def start_service(self, max_retries: int = 150, retry_interval: int = 2) -> bool:
        """启动Qwen-VL服务

        通过scripts/start_qwenvl_vllm.sh脚本启动服务

        Args:
            max_retries: 最大重试次数
            retry_interval: 重试间隔（秒）

        Returns:
            是否成功启动
        """
        if self.is_service_running():
            if self.logger:
                self.logger.info("Qwen-VL服务已在运行")
            return True

        if self.logger:
            self.logger.info("Qwen-VL服务未运行，尝试启动...")

        try:
            script_path = os.path.join(self.base_dir, "scripts", "start_qwenvl_vllm.sh")
            if os.path.exists(script_path):
                subprocess.Popen(
                    ["bash", script_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if self.logger:
                    self.logger.info(f"已启动Qwen-VL服务脚本: {script_path}")

                for attempt in range(max_retries):
                    time.sleep(retry_interval)
                    if self.is_service_running():
                        self.get_model_info()
                        if self.logger:
                            self.logger.info("Qwen-VL服务启动成功")
                        return True

                    if self.logger and (attempt + 1) % 30 == 0:
                        self.logger.info(
                            f"等待Qwen-VL服务启动... ({attempt + 1}/{max_retries})"
                        )

                if self.logger:
                    self.logger.warning("Qwen-VL服务启动超时")
                return False
            else:
                if self.logger:
                    self.logger.warning(f"Qwen-VL启动脚本不存在: {script_path}")
                return False

        except Exception as e:
            if self.logger:
                self.logger.error(f"启动Qwen-VL服务异常: {e}")
            return False

    # 确保Qwen-VL服务就绪
    def ensure_service_ready(self) -> bool:
        """确保Qwen-VL服务已准备就绪

        Returns:
            是否就绪
        """
        if self.logger:
            self.logger.info("正在检查Qwen-VL服务状态...")

        if not self.is_service_running():
            if not self.start_service():
                return False

        if not self.model_info:
            self.get_model_info()

        return True

    def call_model_stream(
        self,
        messages: List[Dict],
        tools: List[Dict] = None,
        max_tokens: int = 8192,
        temperature: float = 0.4,
        top_p: float = 0.4,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
    ) -> Iterator[str]:
        """调用Qwen-VL模型生成响应（流式）

        Args:
            messages: 消息列表，包含系统提示词、历史消息和当前用户消息
            tools: 工具列表，用于工具调用
            max_tokens: 最大生成token数
            temperature: 温度参数
            top_p: top-p采样参数
            frequency_penalty: 频率惩罚
            presence_penalty: 出现惩罚

        Returns:
            Iterator[str]: 流式响应迭代器
        """
        try:
            base_url = f"{self.service_url}/chat/completions"
            
            params = {
                "model": "qwen3-vl",
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "frequency_penalty": frequency_penalty,
                "presence_penalty": presence_penalty,
                "stream": True,
            }

            if tools:
                params["tools"] = tools
                params["tool_choice"] = "auto"

            if self.logger:
                self.logger.info(f"调用Qwen-VL模型(流式): model=qwen3-vl, max_tokens={max_tokens}, temperature={temperature}")
                self.logger.info(f"消息数: {len(messages)}")
                if tools:
                    self.logger.info(f"工具数: {len(tools)}")

            response = requests.post(
                base_url,
                json=params,
                timeout=self.timeout,
                stream=True,
            )

            if response.status_code == 200:
                for line in response.iter_lines():
                    if line:
                        try:
                            line_str = line.decode('utf-8').strip()
                            if line_str.startswith('data:'):
                                data_str = line_str[5:].strip()
                                if data_str == '[DONE]':
                                    break
                                data = json.loads(data_str)
                                
                                choices = data.get('choices', [])
                                if choices:
                                    delta = choices[0].get('delta', {})
                                    content = delta.get('content', '')
                                    if content:
                                        yield content
                        except json.JSONDecodeError:
                            continue
            else:
                if self.logger:
                    self.logger.error(f"模型调用失败: HTTP {response.status_code}, response={response.text[:500]}")
                yield ""

        except Exception as e:
            if self.logger:
                self.logger.error(f"调用模型失败: {e}")
            yield ""
