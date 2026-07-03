#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能体ReAct工作流核心模块

实现标准的ReAct（Reasoning + Acting）智能体执行范式：
1. 思考（Thought）：模型基于当前上下文分析问题、决策下一步动作
2. 行动（Action）：执行工具调用，获取外部信息
3. 观察（Observation）：将工具执行结果回写到上下文
4. 循环迭代：重复以上步骤，直到模型输出最终答案

核心组件：
- 记忆管理器：管理短期记忆和长期记忆
- 工具执行器：执行各类工具调用
- 系统提示词加载器：加载并处理智能体行为规则
- 消息构建器：构建符合模型要求的消息格式
- 模型调用器：调用Qwen-VL模型生成响应
- ReAct循环控制器：协调整个推理流程

配置依赖：
- AGENT_TOOLS：工具列表配置
- AGENT_MODEL_PARAMS：模型调用参数
- AGENT_MAX_TOOL_CALL_ROUNDS：最大工具调用轮次
- AGENT_EMPTY_RESPONSE：模型返回空内容时的默认提示语
- AGENT_TOOL_CALLING_MESSAGE：工具调用进行中的提示文本
- AGENT_ERROR_RESPONSE：模型调用异常时的错误提示语
"""

import os
import json
import base64
import re
import requests
import hashlib
import time
from typing import List, Dict, Any, Optional, Generator

from ..memory import MemoryManager
from ..utils.tool_converter import convert_tools_to_openai_format
from ..utils.tool_executor import ToolExecutor


class ReasoningEngine:
    """智能体ReAct工作流核心引擎

    负责协调智能体的思考、工具调用、结果观察和最终响应生成。
    实现标准的ReAct循环：思考→行动→观察→再思考→...→最终输出。

    属性：
        config: 配置对象，包含所有智能体相关配置
        logger: 日志记录器
        memory_manager: 记忆管理器，处理短期和长期记忆
        tool_executor: 工具执行器，执行各类工具调用
        openai_tools: OpenAI格式的工具列表，用于模型调用
        system_prompt: 系统提示词，定义智能体行为规则
        max_react_steps: 最大工具调用轮次，防止无限循环
    """

    def __init__(self, config, logger=None):
        """初始化推理引擎

        Args:
            config: 配置对象，包含所有智能体相关配置
            logger: 日志记录器，用于记录运行时日志
        """
        self.config = config
        self.logger = logger
        # 初始化记忆管理器，处理短期和长期记忆
        self.memory_manager = MemoryManager(config, logger)
        # 初始化工具执行器，执行各类工具调用
        self.tool_executor = ToolExecutor(config, logger)
        # 将配置中的工具转换为OpenAI格式，用于模型调用
        self.openai_tools = self._init_openai_tools()
        # 加载系统提示词，定义智能体行为规则
        self.system_prompt = self._load_system_prompt()
        # 设置最大工具调用轮次，防止无限循环
        self.max_react_steps = getattr(config, "AGENT_MAX_TOOL_CALL_ROUNDS", 3)

    def _init_openai_tools(self):
        """初始化 OpenAI 格式工具列表

        将配置文件中定义的工具列表转换为模型可识别的OpenAI格式。
        格式转换由tool_converter模块完成，确保工具定义符合OpenAI Function Calling规范。

        Returns:
            List[Dict]: OpenAI格式的工具列表
        """
        tools_config = getattr(self.config, "AGENT_TOOLS", [])
        return convert_tools_to_openai_format(tools_config)

    def _load_system_prompt(self) -> str:
        """加载系统提示词

        从prompt文件中加载系统提示词模板，并动态替换工具列表占位符。
        系统提示词定义了智能体的角色、行为规则和工具使用指南。

        Returns:
            str: 完整的系统提示词
        """
        prompt_path = os.path.join(self.config.PROMPTS_DIR, "agent_system_prompt.txt")
        base_prompt = ""

        if os.path.exists(prompt_path):
            try:
                with open(prompt_path, "r", encoding="utf-8") as f:
                    base_prompt = f.read()
            except Exception as e:
                if self.logger:
                    self.logger.error(f"加载系统提示词失败: {e}")
        
        # 动态替换工具列表占位符，将配置中的工具信息注入提示词
        tools_config = getattr(self.config, "AGENT_TOOLS", [])
        if tools_config:
            tools_text = "\n".join([
                f"- {tool.get('name', '')}: {tool.get('description', '')}"
                for tool in tools_config
            ])
            base_prompt = base_prompt.replace("{TOOLS}", tools_text)

        return base_prompt

    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """执行工具调用（代理方法，兼容旧接口）"""
        return self.tool_executor.run_tool(tool_name, args)

    def _build_messages(
        self,
        user_message: str,
        user_files: List[str],
        memories: Dict[str, List],
        history: List[Dict] = None,
    ) -> List[Dict]:
        """构建 Qwen-VL 格式的消息列表

        将用户消息、历史对话、记忆信息和上传文件整合为模型可识别的消息格式。
        支持文本消息和图像消息（base64编码），遵循OpenAI兼容的消息结构。

        Args:
            user_message: 当前用户消息文本
            user_files: 用户上传的文件路径列表
            memories: 搜索到的相关记忆（短期记忆+长期记忆）
            history: 历史对话记录，用于上下文关联

        Returns:
            List[Dict]: Qwen-VL格式的消息列表，包含系统提示词、历史消息、记忆信息和当前用户消息
        """
        messages = [{"role": "system", "content": self.system_prompt}]

        if history:
            if self.logger:
                self.logger.info(f"处理历史对话记录: {len(history)}条")
            for msg in history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                files = msg.get("files", [])

                if not content and not files:
                    if self.logger:
                        self.logger.info(f"跳过空内容和空文件的历史消息: role={role}")
                    continue

                if role == "user" and files:
                    user_content = []
                    for file_path in files:
                        if file_path.lower().endswith(
                            (".png", ".jpg", ".jpeg", ".webp", ".bmp")
                        ):
                            try:
                                if os.path.exists(file_path):
                                    with open(file_path, "rb") as f:
                                        image_data = f.read()
                                        base64_image = base64.b64encode(image_data).decode("utf-8")
                                    user_content.append(
                                        {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:image/jpeg;base64,{base64_image}"
                                            },
                                        }
                                    )
                                    if self.logger:
                                        self.logger.info(f"历史图片已添加到消息中: {file_path}")
                                else:
                                    if self.logger:
                                        self.logger.warning(f"历史图片文件不存在: {file_path}")
                            except Exception as e:
                                if self.logger:
                                    self.logger.error(f"读取历史图片失败 {file_path}: {e}")
                    
                    if content:
                        user_content.append({"type": "text", "text": content})
                    
                    if len(user_content) == 1 and user_content[0]["type"] == "text":
                        messages.append({"role": role, "content": user_content[0]["text"]})
                    else:
                        messages.append({"role": role, "content": user_content})
                else:
                    messages.append({"role": role, "content": content})

        user_content = []

        if user_files:
            if self.logger:
                self.logger.info(f"开始处理用户上传文件: {len(user_files)}个")

            for file_path in user_files:
                if file_path.lower().endswith(
                    (".png", ".jpg", ".jpeg", ".webp", ".bmp")
                ):
                    if self.logger:
                        self.logger.info(f"处理图片文件: {file_path}")
                    try:
                        if not os.path.exists(file_path):
                            if self.logger:
                                self.logger.error(f"图片文件不存在: {file_path}")
                            continue

                        with open(file_path, "rb") as f:
                            image_data = f.read()
                            base64_image = base64.b64encode(image_data).decode("utf-8")

                        user_content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                },
                            }
                        )

                        if self.logger:
                            self.logger.info(f"图片已成功添加到消息中")

                    except Exception as e:
                        if self.logger:
                            self.logger.error(
                                f"读取图片失败 {file_path}: {e}", exc_info=True
                            )
                elif file_path.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    if self.logger:
                        self.logger.info(f"处理视频文件: {file_path}")
                    try:
                        user_content.append(
                            {
                                "type": "text",
                                "text": "下面是按照时间顺序从一段视频中抽取到的图像：",
                            }
                        )

                        frames = self._extract_video_frames(file_path)
                        for frame_b64 in frames:
                            user_content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{frame_b64}"
                                    },
                                }
                            )

                        if self.logger:
                            self.logger.info(f"视频抽帧完成，共{len(frames)}帧")

                    except Exception as e:
                        if self.logger:
                            self.logger.error(
                                f"处理视频失败 {file_path}: {e}", exc_info=True
                            )

        memory_text = ""
        short_term_memories = memories.get("short_term", [])[:3]
        long_term_memories = memories.get("long_term", [])[:2]
        all_memories = short_term_memories + long_term_memories

        if all_memories:
            memory_text = "\n".join(
                [
                    f"- 用户: {mem.get('user_message', '')}"
                    for mem in all_memories
                    if mem.get("user_message")
                ]
            )

        if memory_text:
            user_text = (
                f"相关记忆：\n{memory_text}\n\n"
                f"{user_message}"
            )
        else:
            user_text = user_message

        user_content.append({"type": "text", "text": user_text})

        if len(user_content) == 1 and user_content[0]["type"] == "text":
            messages.append({"role": "user", "content": user_content[0]["text"]})
        else:
            messages.append({"role": "user", "content": user_content})

        if self.logger:
            self.logger.info(f"构建模型输入消息完成，共{len(messages)}条消息")
            for i, msg in enumerate(messages):
                role = msg.get("role", "")
                content = msg.get("content", "")
                if isinstance(content, str):
                    content_preview = content[:100] + "..." if len(content) > 100 else content
                elif isinstance(content, list):
                    content_types = [item.get("type") for item in content]
                    content_preview = f"数组格式，包含{len(content)}个元素，类型: {content_types}"
                else:
                    content_preview = str(type(content))
                self.logger.info(f"消息{i+1}: role={role}, content={content_preview}")

        return messages

    def _extract_video_frames(self, video_path: str, max_frames: int = 5) -> List[str]:
        """从视频中抽取帧并转换为base64编码"""
        frames = []
        try:
            import cv2

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                if self.logger:
                    self.logger.error(f"无法打开视频文件: {video_path}")
                return frames

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, total_frames // max_frames)

            for i in range(0, total_frames, step):
                if len(frames) >= max_frames:
                    break

                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if ret:
                    _, buffer = cv2.imencode(".jpg", frame)
                    base64_frame = base64.b64encode(buffer).decode("utf-8")
                    frames.append(base64_frame)

            cap.release()

            if self.logger:
                self.logger.info(f"从视频抽取了{len(frames)}帧")

        except ImportError:
            if self.logger:
                self.logger.warning("未安装opencv-python，无法处理视频")
        except Exception as e:
            if self.logger:
                self.logger.error(f"视频抽帧失败: {e}")

        return frames

    def _call_model(self, messages: List[Dict]) -> Dict:
        """调用 Qwen-VL 模型生成响应（非流式）

        发送构建好的消息列表到Qwen-VL服务，获取模型响应。
        支持工具调用解析，兼容OpenAI标准格式和Qwen自定义格式。

        Args:
            messages: 构建好的消息列表，包含系统提示词、历史消息和当前用户消息

        Returns:
            Dict: 包含响应内容、finish_reason和工具调用信息的字典
        """
        model_params = getattr(self.config, "AGENT_MODEL_PARAMS", {})

        try:
            base_url = (
                f"http://{self.config.QWEN_VL_HOST}:{self.config.QWEN_VL_PORT}/v1"
            )
            params = {
                "model": model_params.get("model", "qwen3-vl"),
                "messages": messages,
                "tools": self.openai_tools,
                "tool_choice": "auto",
                "max_tokens": model_params.get("max_tokens", 8192),
                "temperature": model_params.get("temperature", 0.4),
                "top_p": model_params.get("top_p", 0.4),
            }

            if self.logger:
                self.logger.info(
                    f"调用模型参数: model={params['model']}, max_tokens={params['max_tokens']}, temperature={params['temperature']}"
                )
                self.logger.info(f"发送消息数: {len(messages)}")

            response = requests.post(
                f"{base_url}/chat/completions",
                json=params,
                timeout=getattr(self.config, "AGENT_MODEL_TIMEOUT", 120),
            )

            if self.logger:
                self.logger.info(f"模型响应状态码: {response.status_code}")
                self.logger.info(f"模型响应头: {dict(response.headers)}")

            if response.status_code == 200:
                result = response.json()
                
                if self.logger:
                    self.logger.info(f"模型完整响应: {json.dumps(result, ensure_ascii=False, indent=2)[:2000]}")
                
                choice = result["choices"][0]
                message = choice["message"]

                content = message.get("content", "")
                
                if self.logger:
                    self.logger.info(f"模型输出文本结果: {repr(content[:500])}")
                    self.logger.info(f"模型输出内容长度: {len(content)}")

                if not content or content.strip() == "":
                    content = getattr(self.config, "AGENT_EMPTY_RESPONSE", "呃，Zero走神了@_@，请重新对我说。")
                    if self.logger:
                        self.logger.warning("模型返回内容为空，使用默认提示语")

                result_data = {
                    "finish_reason": choice.get("finish_reason"),
                    "content": content,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                }

                if message.get("tool_calls"):
                    tool_calls = []
                    for tc in message["tool_calls"]:
                        try:
                            args = json.loads(tc["function"]["arguments"])
                        except:
                            args = {}
                        tool_calls.append(
                            {
                                "id": tc.get("id", ""),
                                "name": tc["function"]["name"],
                                "arguments": args,
                            }
                        )
                    result_data["tool_calls"] = tool_calls
                    result_data["message"]["tool_calls"] = tool_calls
                    result_data["finish_reason"] = "tool_calls"

                tool_call_match = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', content, re.DOTALL)
                if tool_call_match and not result_data.get("tool_calls"):
                    try:
                        tool_call_json = json.loads(tool_call_match.group(1))
                        tool_name = tool_call_json.get("name", "")
                        tool_args = tool_call_json.get("arguments", {})
                        
                        if tool_name:
                            if self.logger:
                                self.logger.info(f"解析Qwen格式工具调用: {tool_name}, 参数: {tool_args}")
                            
                            result_data["tool_calls"] = [{
                                "id": "",
                                "name": tool_name,
                                "arguments": tool_args,
                            }]
                            result_data["finish_reason"] = "tool_calls"
                            result_data["content"] = content.replace(tool_call_match.group(0), "").strip()
                            
                            if not result_data["content"]:
                                result_data["content"] = getattr(self.config, "AGENT_TOOL_CALLING_MESSAGE", "正在调用工具...")
                    except json.JSONDecodeError as e:
                        if self.logger:
                            self.logger.error(f"解析Qwen格式工具调用失败: {e}")

                if self.logger:
                    self.logger.info(
                        f"模型响应完成, finish_reason={result_data['finish_reason']}, content_length={len(result_data['content'])}, tool_calls={len(result_data.get('tool_calls', []))}"
                    )

                return result_data
            else:
                if self.logger:
                    self.logger.error(
                        f"模型调用失败: HTTP {response.status_code}, response={response.text[:500]}"
                    )
                return {
                    "finish_reason": "stop",
                    "content": getattr(self.config, "AGENT_EMPTY_RESPONSE", "呃，Zero走神了@_@，请重新对我说。"),
                }

        except Exception as e:
            if self.logger:
                self.logger.error(f"模型调用异常: {e}", exc_info=True)
            return {
                "finish_reason": "stop",
                "content": getattr(self.config, "AGENT_ERROR_RESPONSE", "抱歉，我暂时无法回答，请稍后再试。"),
            }

    def _call_model_for_tool(self, messages: List[Dict]) -> Optional[Dict]:
        """非流式调用模型，专门用于获取工具调用结果
        
        当流式调用返回空内容时，使用此方法获取工具调用结果。
        Qwen3-VL在流式模式下传递tools参数时可能返回空内容，但非流式模式正常。
        """
        model_params = getattr(self.config, "AGENT_MODEL_PARAMS", {})
        
        try:
            base_url = (
                f"http://{self.config.QWEN_VL_HOST}:{self.config.QWEN_VL_PORT}/v1"
            )
            params = {
                "model": model_params.get("model", "qwen3-vl"),
                "messages": messages,
                "tools": self.openai_tools,
                "tool_choice": "auto",
                "max_tokens": model_params.get("max_tokens", 8192),
                "temperature": model_params.get("temperature", 0.4),
                "top_p": model_params.get("top_p", 0.4),
            }

            if self.logger:
                self.logger.info(f"非流式工具调用: model={params['model']}, messages={len(messages)}")

            response = requests.post(
                f"{base_url}/chat/completions",
                json=params,
                timeout=getattr(self.config, "AGENT_MODEL_TIMEOUT", 120),
            )

            if response.status_code == 200:
                result = response.json()
                
                if "choices" in result and result["choices"]:
                    choice = result["choices"][0]
                    message = choice["message"]
                    content = message.get("content", "")
                    
                    if self.logger:
                        self.logger.info(f"非流式工具调用结果: {repr(content[:200])}")
                    
                    result_data = {
                        "finish_reason": choice.get("finish_reason"),
                        "content": content,
                        "tool_calls": [],
                    }
                    
                    if message.get("tool_calls"):
                        tool_calls = []
                        for tc in message["tool_calls"]:
                            try:
                                args = json.loads(tc["function"]["arguments"])
                            except:
                                args = {}
                            tool_calls.append({
                                "id": tc.get("id", ""),
                                "name": tc["function"]["name"],
                                "arguments": args,
                            })
                        result_data["tool_calls"] = tool_calls
                        result_data["finish_reason"] = "tool_calls"
                    
                    tool_call_match = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', content, re.DOTALL)
                    if tool_call_match and not result_data["tool_calls"]:
                        try:
                            tool_call_json = json.loads(tool_call_match.group(1))
                            tool_name = tool_call_json.get("name", "")
                            tool_args = tool_call_json.get("arguments", {})
                            
                            if tool_name:
                                if self.logger:
                                    self.logger.info(f"解析Qwen格式工具调用(非流式): {tool_name}, 参数: {tool_args}")
                                
                                result_data["tool_calls"] = [{
                                    "id": "",
                                    "name": tool_name,
                                    "arguments": tool_args,
                                }]
                                result_data["finish_reason"] = "tool_calls"
                                result_data["content"] = content.replace(tool_call_match.group(0), "").strip()
                                
                                if not result_data["content"]:
                                    result_data["content"] = getattr(self.config, "AGENT_TOOL_CALLING_MESSAGE", "正在调用工具...")
                        except json.JSONDecodeError:
                            pass
                    
                    return result_data
            
            return None
        
        except Exception as e:
            if self.logger:
                self.logger.error(f"非流式工具调用失败: {e}")
            return None

    def _call_model_stream(
        self, messages: List[Dict], collect_tool_calls: bool = True
    ) -> Generator:
        """调用 Qwen-VL 模型生成响应（流式）"""
        model_params = getattr(self.config, "AGENT_MODEL_PARAMS", {})

        try:
            base_url = (
                f"http://{self.config.QWEN_VL_HOST}:{self.config.QWEN_VL_PORT}/v1"
            )
            params = {
                "model": model_params.get("model", "qwen3-vl"),
                "messages": messages,
                "tools": self.openai_tools if collect_tool_calls else None,
                "tool_choice": "auto" if collect_tool_calls else None,
                "max_tokens": model_params.get("max_tokens", 8192),
                "temperature": model_params.get("temperature", 0.4),
                "top_p": model_params.get("top_p", 0.4),
                "stream": True,
            }

            if self.logger:
                self.logger.info(
                    f"流式调用模型参数: model={params['model']}, max_tokens={params['max_tokens']}"
                )
                self.logger.info(f"工具调用模式: {collect_tool_calls}")
                self.logger.info(f"发送消息数: {len(messages)}")

            response = requests.post(
                f"{base_url}/chat/completions",
                json=params,
                timeout=getattr(self.config, "AGENT_MODEL_TIMEOUT", 120),
                stream=True,
            )

            if self.logger:
                self.logger.info(f"流式模型响应状态码: {response.status_code}")

            if response.status_code == 200:
                tool_calls_buffer = []
                total_content_len = 0
                finish_reason = None
                full_content = ""

                for line in response.iter_lines():
                    if line:
                        line_str = line.decode("utf-8").strip()
                        if line_str.startswith("data: "):
                            try:
                                data = json.loads(line_str[6:])
                                
                                if data.get("choices"):
                                    delta = data["choices"][0].get("delta", {})
                                    finish_reason = data["choices"][0].get(
                                        "finish_reason"
                                    )

                                    if delta.get("content"):
                                        content = delta["content"]
                                        full_content += content
                                        total_content_len += len(content)
                                        yield {"type": "content", "data": content}
                                    if collect_tool_calls and delta.get("tool_calls"):
                                        for tc in delta["tool_calls"]:
                                            if tc.get("function", {}).get("name"):
                                                tool_calls_buffer.append(
                                                    {
                                                        "id": tc.get("id", ""),
                                                        "name": tc["function"]["name"],
                                                        "arguments": "",
                                                    }
                                                )
                                            elif tc.get("function", {}).get(
                                                "arguments"
                                            ):
                                                if tool_calls_buffer:
                                                    tool_calls_buffer[-1][
                                                        "arguments"
                                                    ] += tc["function"]["arguments"]
                            except json.JSONDecodeError:
                                pass

                if self.logger:
                    self.logger.info(f"流式响应结束，总内容长度: {total_content_len}")
                    self.logger.info(f"finish_reason: {finish_reason}")
                    self.logger.info(f"模型输出文本结果: {repr(full_content[:500])}")

                if total_content_len == 0 and not tool_calls_buffer:
                    if self.logger:
                        self.logger.warning("模型返回内容为空")

                parsed_tool_calls = []
                if tool_calls_buffer:
                    for tc in tool_calls_buffer:
                        try:
                            tc["arguments"] = json.loads(tc["arguments"])
                        except:
                            tc["arguments"] = {}
                        parsed_tool_calls.append(tc)

                if not parsed_tool_calls and full_content:
                    tool_call_match = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', full_content, re.DOTALL)
                    if not tool_call_match:
                        tool_call_match = re.search(r'<tool_call>(.*?)</tool_call>', full_content, re.DOTALL)
                    
                    if tool_call_match:
                        try:
                            tool_call_json = json.loads(tool_call_match.group(1))
                            tool_name = tool_call_json.get("name", "")
                            tool_args = tool_call_json.get("arguments", {})
                            
                            if tool_name:
                                if self.logger:
                                    self.logger.info(f"解析Qwen格式工具调用(流式): {tool_name}, 参数: {tool_args}")
                                
                                parsed_tool_calls = [{
                                    "id": "",
                                    "name": tool_name,
                                    "arguments": tool_args,
                                }]
                                finish_reason = "tool_calls"
                                
                                full_content = full_content.replace(tool_call_match.group(0), "").strip()
                                if not full_content:
                                    full_content = getattr(self.config, "AGENT_TOOL_CALLING_MESSAGE", "正在调用工具...")
                        except json.JSONDecodeError as e:
                            if self.logger:
                                self.logger.error(f"解析Qwen格式工具调用失败(流式): {e}, content={repr(full_content)}")
                
                if parsed_tool_calls and finish_reason != "tool_calls":
                    if self.logger:
                        self.logger.info(f"检测到工具调用但finish_reason不是tool_calls，强制修改为tool_calls")
                    finish_reason = "tool_calls"

                if total_content_len == 0 and collect_tool_calls:
                    if self.logger:
                        self.logger.warning("流式调用返回空内容，尝试非流式调用获取工具调用")
                    
                    non_stream_result = self._call_model_for_tool(messages)
                    if non_stream_result:
                        full_content = non_stream_result.get("content", "")
                        parsed_tool_calls = non_stream_result.get("tool_calls", [])
                        finish_reason = non_stream_result.get("finish_reason", "stop")
                        total_content_len = len(full_content)

                yield {
                    "type": "finish",
                    "finish_reason": finish_reason,
                    "tool_calls": parsed_tool_calls,
                    "content_length": total_content_len,
                    "full_content": full_content,
                }
            else:
                if self.logger:
                    self.logger.error(f"流式模型调用失败: HTTP {response.status_code}")
                    self.logger.error(f"错误响应内容: {response.text[:500]}")
                    self.logger.error(f"请求消息数: {len(messages)}")
                    for i, msg in enumerate(messages):
                        role = msg.get("role", "")
                        has_tool_calls = msg.get("tool_calls") is not None
                        has_tool_call_id = msg.get("tool_call_id") is not None
                        self.logger.error(f"消息{i+1}: role={role}, has_tool_calls={has_tool_calls}, has_tool_call_id={has_tool_call_id}")
                empty_response = getattr(self.config, "AGENT_EMPTY_RESPONSE", "呃，Zero走神了@_@，请重新对我说。")
                yield {
                    "type": "content",
                    "data": empty_response,
                }
                yield {
                    "type": "finish",
                    "finish_reason": "stop",
                    "tool_calls": [],
                    "content_length": len(empty_response),
                }

        except Exception as e:
            if self.logger:
                self.logger.error(f"流式模型调用异常: {e}", exc_info=True)
            yield {"type": "error", "data": getattr(self.config, "AGENT_ERROR_RESPONSE", "抱歉，我暂时无法回答，请稍后再试。")}

    def reason(
        self,
        user_message: str,
        user_files: List[str] = None,
        session_id: str = None,
        history: List[Dict] = None,
    ) -> Dict[str, Any]:
        """执行推理流程（非流式）- ReAct 主循环

        实现标准的ReAct智能体执行范式：
        1. 搜索相关记忆（短期记忆+长期记忆）
        2. 构建模型输入消息
        3. 调用模型生成响应
        4. 检测工具调用，执行工具并获取结果
        5. 将工具结果追加到消息列表，继续循环
        6. 直到模型输出最终答案或达到最大轮次

        Args:
            user_message: 用户消息文本
            user_files: 用户上传的文件列表
            session_id: 会话ID
            history: 历史对话记录

        Returns:
            Dict: 推理结果，包含success状态、response响应内容、action类型和data数据
        """
        try:
            # 根据用户消息查询相关记忆（短期记忆+长期记忆）
            relevant_memories = self.tool_executor.memory_search_tool.search_all(
                user_message, limit=5
            )
            
            # 构建 OpenAI 格式的消息列表，包含系统提示词、历史消息和当前用户消息
            messages = self._build_messages(
                user_message, user_files, relevant_memories, history
            )
            
            # 执行 ReAct 主循环，最多循环max_react_steps轮，防止无限循环
            for step in range(self.max_react_steps):
                # 调用模型获取响应（非流式）
                response = self._call_model(messages)
                
                # 模型给出完整回答（finish_reason为"stop"），返回最终结果
                if response.get("finish_reason") == "stop":
                    return {
                        "success": True,
                        "response": response.get("content", ""),
                        "action": "chat",
                        "data": {"memories": relevant_memories},
                    }
                
                # 模型需要工具调用（finish_reason为"tool_calls"）
                if response.get("finish_reason") == "tool_calls":
                    tool_calls = response.get("tool_calls", [])
                    # 将模型的工具调用消息追加到消息列表
                    messages.append(response.get("message"))

                    # 遍历并执行每个工具调用
                    for tool_call in tool_calls:
                        tool_name = tool_call.get("name", "")
                        tool_args = tool_call.get("arguments", {})

                        if self.logger:
                            self.logger.info(
                                f"执行工具调用: {tool_name}, 参数: {tool_args}"
                            )

                        # 执行工具调用，获取工具结果
                        tool_result = self.tool_executor.run_tool(tool_name, tool_args)
                        observation = json.dumps(tool_result, ensure_ascii=False)

                        # 将工具执行结果（observation）追加到消息列表
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.get("id", ""),
                                "content": observation,
                            }
                        )

                    # 继续下一轮循环，让模型基于工具结果继续推理
                    continue

            # 达到最大轮次仍未结束，强制模型基于已有信息总结答案
            final_response = self._call_model(
                messages
                + [{"role": "user", "content": "请基于以上信息直接给出最终答案"}]
            )
            return {
                "success": True,
                "response": final_response.get("content", ""),
                "action": "chat",
                "data": {"memories": relevant_memories},
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"推理引擎异常: {e}")
            return {
                "success": False,
                "error": str(e),
                "response": getattr(self.config, "AGENT_ERROR_RESPONSE", "抱歉，我遇到了一些问题，请稍后再试。"),
            }

    def reason_stream(
        self,
        user_message: str,
        user_files: List[str] = None,
        session_id: str = None,
        history: List[Dict] = None,
    ) -> Generator[str, None, None]:
        """执行推理流程（流式）- ReAct 主循环

        实现标准的ReAct智能体执行范式，支持流式输出：
        1. 搜索相关记忆（短期记忆+长期记忆）
        2. 构建模型输入消息
        3. 调用模型生成响应（流式）
        4. 检测工具调用，执行工具并获取结果
        5. 将工具结果追加到消息列表，继续循环
        6. 直到模型输出最终答案或达到最大轮次

        Args:
            user_message: 用户消息文本
            user_files: 用户上传的文件列表
            session_id: 会话ID
            history: 历史对话记录

        Yields:
            str: 流式输出的内容，包括文本响应、工具调用标记、状态更新等
        """
        try:
            if self.logger:
                self.logger.info(f"===== 智能体React推理流程开始 =====")
                self.logger.info(f"会话ID: {session_id}")
                self.logger.info(f"用户消息: {user_message}")
                self.logger.info(f"上传文件数: {len(user_files) if user_files else 0}")
                if user_files:
                    self.logger.info(f"上传文件列表: {user_files}")
                    for f in user_files:
                        if os.path.exists(f):
                            file_size = os.path.getsize(f)
                            self.logger.info(f"文件存在: {f}, 大小: {file_size} bytes")
                        else:
                            self.logger.error(f"文件不存在: {f}")

            # 根据用户消息查询相关记忆（短期记忆+长期记忆）
            relevant_memories = self.tool_executor.memory_search_tool.search_all(
                user_message, limit=5
            )

            if self.logger:
                self.logger.info(
                    f"搜索到相关记忆: {len(relevant_memories.get('short_term', []))}条短期记忆, {len(relevant_memories.get('long_term', []))}条长期记忆"
                )
                for i, mem in enumerate(relevant_memories.get("short_term", [])):
                    self.logger.info(f"短期记忆{i+1}: {mem.get('user_message', '')}...")
                for i, mem in enumerate(relevant_memories.get("long_term", [])):
                    self.logger.info(f"长期记忆{i+1}: {mem.get('user_message', '')}...")

            # 构建 OpenAI 格式的消息列表
            messages = self._build_messages(
                user_message, user_files, relevant_memories, history
            )

            if self.logger:
                self.logger.info(f"模型输入消息总数: {len(messages)}条")
                for i, msg in enumerate(messages):
                    role = msg.get("role", "")
                    content_type = type(msg.get("content"))
                    self.logger.info(f"消息{i+1}: role={role}")
                    if isinstance(msg.get("content"), str):
                        self.logger.info(f"消息{i+1}内容: {msg.get('content')}...")

            # 执行 ReAct 主循环，最多循环max_react_steps轮
            for step in range(self.max_react_steps):
                if self.logger:
                    self.logger.info(f"===== ReAct 第 {step+1} 轮 =====")
                    self.logger.info(f"当前消息数: {len(messages)}")
                    for i, msg in enumerate(messages):
                        role = msg.get("role", "")
                        content_preview = str(msg.get("content", ""))[:50] if isinstance(msg.get("content"), str) else f"[{type(msg.get('content')).__name__}]"
                        tool_call_info = f", tool_calls={len(msg.get('tool_calls', []))}" if msg.get("tool_calls") else ""
                        tool_call_id_info = f", tool_call_id={msg.get('tool_call_id', '')[:10]}" if msg.get("tool_call_id") else ""
                        self.logger.info(f"消息{i+1}: role={role}, content={content_preview}{tool_call_info}{tool_call_id_info}")

                # 重置响应缓冲区和工具调用状态
                response_buffer = ""
                finish_reason = None
                tool_calls = []

                if self.logger:
                    self.logger.info(f"调用模型生成响应...")

                # 调用模型生成响应（流式）
                for chunk in self._call_model_stream(messages, collect_tool_calls=True):
                    if chunk["type"] == "content":
                        # 流式输出文本内容
                        response_buffer += chunk["data"]
                        yield chunk["data"]
                    elif chunk["type"] == "finish":
                        # 处理finish事件，获取工具调用信息
                        finish_reason = chunk.get("finish_reason")
                        tool_calls = chunk.get("tool_calls", [])
                        full_content = chunk.get("full_content", response_buffer)
                        if self.logger:
                            self.logger.info(f"finish事件: finish_reason={finish_reason}, tool_calls数量={len(tool_calls)}, full_content长度={len(full_content)}")
                            if tool_calls:
                                self.logger.info(f"工具调用详情: {json.dumps(tool_calls, ensure_ascii=False)}")
                    elif chunk["type"] == "error":
                        # 处理错误事件
                        yield chunk["data"]
                        return

                if self.logger:
                    self.logger.info(f"模型响应长度: {len(response_buffer)} 字符")
                    self.logger.info(f"finish_reason: {finish_reason}")
                    self.logger.info(f"工具调用数: {len(tool_calls)}")
                    self.logger.info(f"full_content: {repr(full_content[:200])}")

                # 模型返回空内容时的重试逻辑（不带工具配置）
                if not response_buffer.strip() and finish_reason == "stop":
                    if self.logger:
                        self.logger.warning("模型返回空内容，重试一次不带工具配置的调用")
                    
                    response_buffer = ""
                    finish_reason = None
                    tool_calls = []
                    
                    for chunk in self._call_model_stream(messages, collect_tool_calls=False):
                        if chunk["type"] == "content":
                            response_buffer += chunk["data"]
                            yield chunk["data"]
                        elif chunk["type"] == "finish":
                            finish_reason = chunk.get("finish_reason")
                            tool_calls = chunk.get("tool_calls", [])
                            full_content = chunk.get("full_content", response_buffer)
                        elif chunk["type"] == "error":
                            yield chunk["data"]
                            return

                    if self.logger:
                        self.logger.info(f"重试后响应长度: {len(response_buffer)} 字符")
                        self.logger.info(f"重试后finish_reason: {finish_reason}")

                detected_tool_calls = []
                assistant_content = response_buffer

                tool_calling_message = getattr(self.config, "AGENT_TOOL_CALLING_MESSAGE", "正在调用工具...")
                tool_call_tag = getattr(self.config, "AGENT_TOOL_CALL_TAG", "<tool_call>")
                
                if finish_reason == "tool_calls" and tool_calls:
                    detected_tool_calls = tool_calls
                elif tool_calling_message in response_buffer or tool_call_tag in response_buffer:
                    tool_call_match = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', response_buffer, re.DOTALL)
                    if not tool_call_match:
                        tool_call_match = re.search(r'<tool_call>(.*?)</tool_call>', response_buffer, re.DOTALL)
                    
                    if tool_call_match:
                        try:
                            tool_call_json = json.loads(tool_call_match.group(1))
                            tool_name = tool_call_json.get("name", "")
                            tool_args = tool_call_json.get("arguments", {})
                            
                            if tool_name:
                                if self.logger:
                                    self.logger.info(f"从响应文本中解析到工具调用: {tool_name}, 参数: {tool_args}")
                                
                                detected_tool_calls = [{"id": "", "name": tool_name, "arguments": tool_args}]
                                assistant_content = response_buffer.replace(tool_call_match.group(0), "").strip()
                        except json.JSONDecodeError as e:
                            if self.logger:
                                self.logger.error(f"解析Qwen格式工具调用失败: {e}")

                if detected_tool_calls:
                    formatted_tool_calls = []
                    for tc in detected_tool_calls:
                        name = tc.get("name", "")
                        tc_id = tc.get("id", f"call_{hashlib.md5(f'{name}_{time.time()}'.encode()).hexdigest()[:12]}")
                        formatted_tool_calls.append({
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(tc.get("arguments", {}), ensure_ascii=False),
                            }
                        })
                    
                    assistant_msg = {
                        "role": "assistant",
                        "content": assistant_content,
                        "tool_calls": formatted_tool_calls,
                    }
                    messages.append(assistant_msg)

                    if self.logger:
                        self.logger.info(f"检测到工具调用，开始执行...")

                    for formatted_tc in formatted_tool_calls:
                        tool_name = formatted_tc["function"]["name"]
                        tool_args_str = formatted_tc["function"]["arguments"]
                        tool_call_id = formatted_tc["id"]
                        
                        try:
                            tool_args = json.loads(tool_args_str)
                        except:
                            tool_args = {}

                        if self.logger:
                            self.logger.info(
                                f"执行工具调用: {tool_name}, 参数: {json.dumps(tool_args, ensure_ascii=False)}"
                            )

                        if assistant_content:
                            yield f"[THINKING]{assistant_content}[/THINKING]"

                        tool_call_data = [{"name": tool_name, "arguments": tool_args}]
                        yield f"[TOOL_CALL]{json.dumps(tool_call_data, ensure_ascii=False)}[/TOOL_CALL]"

                        yield f"[STATUS]执行工具: {tool_name}[/STATUS]"

                        tool_result = self.tool_executor.run_tool(tool_name, tool_args)

                        if self.logger:
                            self.logger.info(
                                f"工具执行结果: success={tool_result.get('success')}, message={tool_result.get('message', '')[:100]}..."
                            )

                        if tool_result.get("success"):
                            observation = json.dumps(tool_result, ensure_ascii=False)
                            yield f"[OBSERVATION]{observation}[/OBSERVATION]"
                            yield f"[STATUS]工具执行完成[/STATUS]"
                        else:
                            observation = json.dumps(tool_result, ensure_ascii=False)
                            yield f"[OBSERVATION]{observation}[/OBSERVATION]"
                            yield f"[STATUS]工具执行失败: {tool_result.get('message', '未知错误')}[/STATUS]"

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": observation,
                            }
                        )

                    continue

                if not response_buffer.strip():
                    last_tool_result = None
                    for msg in reversed(messages):
                        if msg.get("role") == "tool":
                            try:
                                tool_result = json.loads(msg.get("content", "{}"))
                                if tool_result.get("success"):
                                    last_tool_result = tool_result
                                    break
                            except Exception as e:
                                if self.logger:
                                    self.logger.error(f"解析工具响应失败: {e}, content={msg.get('content', '')[:100]}")
                    
                    if self.logger:
                        self.logger.info(f"工具响应检查: last_tool_result={last_tool_result}")
                    
                    if last_tool_result:
                        result_val = last_tool_result.get("result")
                        if result_val is not None:
                            response_buffer = f"计算结果：{result_val}"
                            yield response_buffer
                        else:
                            response_buffer = "呃，Zero走神了@_@，请重新对我说。"
                            yield response_buffer
                    else:
                        response_buffer = "呃，Zero走神了@_@，请重新对我说。"
                        yield response_buffer

                if self.logger:
                    self.logger.info(
                        f"直接输出最终答案，长度: {len(response_buffer)} 字符"
                    )

                if self.logger:
                    self.logger.info(f"===== 智能体推理流程结束 =====")
                return

            if self.logger:
                self.logger.info(
                    f"已达到最大推理次数({self.max_react_steps}轮)，直接总结"
                )

            final_messages = messages + [
                {"role": "user", "content": "请基于以上信息直接给出最终答案"}
            ]
            for chunk in self._call_model_stream(
                final_messages, collect_tool_calls=False
            ):
                if chunk["type"] == "content":
                    yield chunk["data"]
                elif chunk["type"] == "finish":
                    break
                elif chunk["type"] == "error":
                    yield chunk["data"]
                    break

            if self.logger:
                self.logger.info(f"===== 智能体推理流程结束 =====")

        except Exception as e:
            if self.logger:
                self.logger.error(f"推理引擎异常: {e}", exc_info=True)
            yield "抱歉，我遇到了一些问题，请稍后再试。"
