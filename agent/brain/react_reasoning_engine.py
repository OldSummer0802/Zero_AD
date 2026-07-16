#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能体ReAct工作流核心引擎

实现标准的ReAct（Reasoning + Acting）智能体工作流范式：
1. 思考（Thought）：模型基于当前上下文分析问题、决策下一步要进行的动作(调用工具 or 直接给出回复)
2. 行动（Action）：执行工具调用，获取外部信息
3. 观察（Observation）：将工具执行结果回写到上下文
4. 循环迭代：重复以上步骤，直到模型输出最终答案

核心组件：
- 记忆管理器：管理短期记忆和长期记忆
- 工具执行器：执行各类工具调用
- 系统提示词加载器：加载并处理智能体行为规则
- 消息构建器：构建符合模型要求的消息格式
- 模型调用器：调用Qwen-VL模型生成响应
- ReAct循环控制器：协调整个React推理流程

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
from ..skills import SkillManager


# 智能体React推理引擎
class ReactReasoningEngine:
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

    def __init__(self, config, logger=None, body=None):
        """初始化推理引擎

        Args:
            config: 配置对象，包含所有智能体相关配置
            logger: 日志记录器，用于记录运行时日志
            body: 智能体身体对象
        """
        self.config = config
        self.logger = logger
        # 智能体身体
        self._body = body
        # 初始化记忆管理器 处理短期和长期记忆
        self.memory_manager = MemoryManager(config, logger)
        # 初始化工具执行器，执行各类工具调用
        self.tool_executor = ToolExecutor(config, logger)
        # 给工具执行器设置身体
        self.tool_executor.set_body(body)
        # 将配置中的工具转换为OpenAI格式，用于模型调用
        self.openai_tools = self._init_openai_tools()
        # 设置最大工具调用轮次，防止无限循环
        self.max_react_steps = getattr(config, "AGENT_MAX_TOOL_CALL_ROUNDS", 3)
        # 初始化skill技能管理器，注入现有依赖
        self.skill_manager = SkillManager(
            config=config,
            logger=logger,
            tool_executor=self.tool_executor,
            body=body,
            openai_tools=self.openai_tools,
        )
        # 合并原子工具 + 技能工具，统一传给模型
        skill_tools = self.skill_manager.get_skills_as_tools()
        self.openai_tools = self.openai_tools + skill_tools

        # 在技能工具添加完成后再加载系统提示词，确保提示词中包含技能信息
        self.system_prompt = self._load_system_prompt()

    # 初始化OpenAI格式工具列表
    def _init_openai_tools(self):
        """初始化 OpenAI 格式工具列表

        将配置文件中定义的工具列表转换为模型可识别的OpenAI格式。
        格式转换由tool_converter模块完成，确保工具定义符合OpenAI Function Calling规范。

        Returns:
            List[Dict]: OpenAI格式的工具列表
        """
        tools_config = getattr(self.config, "AGENT_TOOLS", [])
        return convert_tools_to_openai_format(tools_config)

    # 加载React系统提示词
    def _load_system_prompt(self) -> str:
        """加载React系统提示词

        从prompt文件中加载系统提示词模板，并动态替换工具列表占位符。
        系统提示词定义了智能体的角色、行为规则和工具使用指南。

        Returns:
            str: 完整的系统提示词
        """
        prompt_path = os.path.join(self.config.PROMPTS_DIR, "react_system_prompt.txt")
        base_prompt = ""
        if os.path.exists(prompt_path):
            try:
                with open(prompt_path, "r", encoding="utf-8") as f:
                    base_prompt = f.read()
            except Exception as e:
                if self.logger:
                    self.logger.error(f"加载React系统提示词失败: {e}")

        # 动态替换工具列表占位符，将配置中的工具信息注入提示词
        tools_config = getattr(self.config, "AGENT_TOOLS", [])
        all_tools_text = []

        # 添加配置中的原子工具
        if tools_config:
            all_tools_text.extend(
                [
                    f"- {tool.get('name', '')}: {tool.get('description', '')} 输入参数：{tool.get('parameters', '')}"
                    for tool in tools_config
                ]
            )

        # 添加技能工具
        if hasattr(self, "skill_manager") and self.skill_manager:
            skill_tools = self.skill_manager.get_skills_as_tools()
            for tool in skill_tools:
                func = tool.get("function", {})
                name = func.get("name", "")
                desc = func.get("description", "")
                params = func.get("parameters", {})
                all_tools_text.append(f"- {name}: {desc} 输入参数：{params}")

        if all_tools_text:
            tools_text = "\n".join(all_tools_text)
            base_prompt = base_prompt.replace("{TOOLS}", tools_text)

        return base_prompt

    # 执行工具调用
    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """执行工具调用（代理方法，兼容旧接口）"""
        return self.tool_executor.run_tool(tool_name, args)

    # 从视频中抽取帧并转换为base64编码，同时保存为临时文件,方便智能体调用工具进行处理
    def _extract_video_frames(
        self, video_path: str, max_frames: int = 10
    ) -> Dict[str, list]:
        """从视频中抽取帧并转换为base64编码，同时保存为临时文件

        每隔2秒抽取一帧图片，在每个2秒区间内随机挑选一帧作为代表，最多抽取max_frames帧。

        Returns:
            dict: 包含 'frames' (base64列表) 和 'frame_paths' (文件路径列表)
        """
        result = {"frames": [], "frame_paths": []}

        if not os.path.exists(video_path):
            if self.logger:
                self.logger.error(f"视频文件不存在: {video_path}")
            return result

        if not os.path.isfile(video_path):
            if self.logger:
                self.logger.error(f"路径不是文件: {video_path}")
            return result

        try:
            import cv2
            import random
            from datetime import datetime

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                if self.logger:
                    self.logger.error(
                        f"无法打开视频文件: {video_path}，请检查视频格式是否支持"
                    )
                return result

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0 or total_frames <= 0:
                if self.logger:
                    self.logger.error(
                        f"无法获取视频信息，fps={fps}, total_frames={total_frames}"
                    )
                cap.release()
                return result

            if self.logger:
                self.logger.info(
                    f"视频信息: 帧率={fps:.2f}, 总帧数={total_frames}, 时长={total_frames/fps:.2f}秒"
                )

            interval_seconds = 2
            frames_per_interval = max(1, int(fps * interval_seconds))

            num_intervals = min(
                max_frames,
                max(1, (total_frames + frames_per_interval - 1) // frames_per_interval),
            )

            video_name = os.path.splitext(os.path.basename(video_path))[0]
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.join(os.path.dirname(video_path), "video_frames")
            os.makedirs(output_dir, exist_ok=True)

            for interval_idx in range(num_intervals):
                start_frame = interval_idx * frames_per_interval
                end_frame = min((interval_idx + 1) * frames_per_interval, total_frames)

                if start_frame >= end_frame:
                    break

                random_frame_idx = random.randint(start_frame, end_frame - 1)

                cap.set(cv2.CAP_PROP_POS_FRAMES, random_frame_idx)
                ret, frame = cap.read()
                if ret:
                    _, buffer = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
                    )
                    base64_frame = base64.b64encode(buffer).decode("utf-8")
                    result["frames"].append(base64_frame)

                    frame_filename = f"{video_name}_frame_{interval_idx+1}.jpg"
                    frame_path = os.path.join(output_dir, frame_filename)
                    cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    result["frame_paths"].append(frame_path)

                    if self.logger:
                        timestamp = random_frame_idx / fps
                        self.logger.info(
                            f"第{interval_idx+1}个区间: 在{timestamp:.2f}秒处抽取了第{random_frame_idx}帧，保存到: {frame_path}"
                        )
                else:
                    if self.logger:
                        self.logger.warning(
                            f"第{interval_idx+1}个区间: 读取帧失败，帧索引={random_frame_idx}"
                        )

            cap.release()

            if self.logger:
                self.logger.info(
                    f"从视频抽取了{len(result['frames'])}帧，帧率: {fps:.2f}，间隔: {interval_seconds}秒（随机采样）"
                )

            if len(result["frames"]) == 0:
                if self.logger:
                    self.logger.error(f"视频抽帧失败，未抽取到任何帧: {video_path}")

        except ImportError:
            if self.logger:
                self.logger.warning("未安装opencv-python，无法处理视频")
        except Exception as e:
            if self.logger:
                self.logger.error(f"视频抽帧失败: {e}", exc_info=True)

        return result

    # 构建输入给qwen-vl模型的消息列表
    def _build_messages(
        self,
        user_message: str,
        positive_files: List[str] = None,
        detect_files: List[str] = None,
        memories: Dict[str, List] = None,
        history: List[Dict] = None,
    ) -> List[Dict]:
        """构建 Qwen-VL 格式的消息列表

        将用户消息、历史对话、记忆信息和上传文件整合为模型可识别的消息格式。
        支持文本消息和图像消息（base64编码），遵循OpenAI兼容的消息结构。
        支持Few-shot正样本学习：当同时上传正样本和待检测样本时，构建结构化的Few-shot消息。

        Args:
            user_message: 当前用户消息文本
            positive_files: 用户上传的正样本文件路径列表
            detect_files: 用户上传的待检测文件路径列表
            memories: 搜索到的相关记忆（短期记忆+长期记忆）
            history: 历史对话记录，用于上下文关联

        Returns:
            List[Dict]: Qwen-VL格式的消息列表，包含系统提示词、历史消息、记忆信息和当前用户消息
        """
        positive_files = positive_files or []
        detect_files = detect_files or []
        memories = memories or {}
        # 添加系统提示词
        messages = [{"role": "system", "content": self.system_prompt}]

        # 处理历史对话消息记录
        if history:
            if self.logger:
                self.logger.info(f"处理历史对话记录: {len(history)}条")
            max_history_rounds = getattr(self.config, "MAX_HISTORY_ROUNDS", 5)
            if max_history_rounds > 0 and len(history) > max_history_rounds * 2:
                truncated_count = len(history) - max_history_rounds * 2
                history = history[-max_history_rounds * 2 :]
                if self.logger:
                    self.logger.info(
                        f"历史对话过长，已截断前{truncated_count}条，保留最近{len(history)}条"
                    )
            for msg in history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                files = msg.get("files", [])
                hist_positive_files = msg.get("positive_files", [])
                hist_detect_files = msg.get("detect_files", [])
                tool_calls = msg.get("tool_calls", [])

                if (
                    not content
                    and not files
                    and not hist_detect_files
                    and not hist_positive_files
                ):
                    continue

                # 清理历史消息中的工具调用标签，避免模型学习到混合模式
                clean_content = re.sub(
                    r"<tool_call>[\s\S]*?</tool_call>", "", content
                ).strip()
                if not clean_content:
                    clean_content = content

                if role == "user" and (
                    files or hist_detect_files or hist_positive_files
                ):
                    file_paths_text = ""
                    if hist_positive_files:
                        file_paths_text += (
                            f"正样本文件: {', '.join(hist_positive_files)}\n"
                        )
                    if hist_detect_files:
                        file_paths_text += (
                            f"待检测文件: {', '.join(hist_detect_files)}\n"
                        )
                    if files:
                        file_paths_text += f"上传文件: {', '.join(files)}\n"

                    if clean_content:
                        msg_content = f"{clean_content}\n{file_paths_text}".strip()
                    else:
                        msg_content = file_paths_text.strip()

                    messages.append({"role": role, "content": msg_content})
                else:
                    if role == "assistant" and tool_calls:
                        formatted_tool_calls = []
                        for tc in tool_calls:
                            formatted_tool_calls.append(
                                {
                                    "id": tc.get("id", ""),
                                    "type": "function",
                                    "function": {
                                        "name": tc.get("name", ""),
                                        "arguments": json.dumps(
                                            tc.get("arguments", {}), ensure_ascii=False
                                        ),
                                    },
                                }
                            )
                        messages.append(
                            {
                                "role": role,
                                "content": clean_content,
                                "tool_calls": formatted_tool_calls,
                            }
                        )
                    elif role == "assistant" and "<tool_call>" in content:
                        messages.append({"role": role, "content": content})
                    else:
                        messages.append({"role": role, "content": clean_content})

        # 构建当前的用户消息内容
        user_content = []
        # 处理用户上传的文件列表
        all_files = positive_files + detect_files
        if self.logger:
            self.logger.info("===== 开始处理用户上传文件 =====")
            self.logger.info(
                f"正样本文件数: {len(positive_files)}, 待检测文件数: {len(detect_files)}"
            )
        # 检查用户上传的文件中是否有正样本图像、待检测图像或视频
        has_positive_images = any(
            f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
            for f in positive_files
        )
        has_detect_images = any(
            f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
            for f in detect_files
        )
        has_detect_video = any(
            f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")) for f in detect_files
        )
        # 将用户上传的图像/视频文件添加到消息列表中
        # 如果有正样本图像，需要构建为Few-shot消息格式
        if has_positive_images and (has_detect_images or has_detect_video):
            if self.logger:
                self.logger.info("检测到正样本和待检测样本同时存在，构建Few-shot消息")

            user_content.append(
                {
                    "type": "text",
                    "text": "进行故障检测，下面这些是没有故障的正样本图像：",
                }
            )
            for idx, file_path in enumerate(positive_files):
                file_ext = os.path.splitext(file_path)[1].lower()
                if file_ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    try:
                        if not os.path.exists(file_path):
                            if self.logger:
                                self.logger.error(f"正样本图片文件不存在: {file_path}")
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
                            self.logger.info(f"正样本图片 {idx+1} 已添加")
                    except Exception as e:
                        if self.logger:
                            self.logger.error(
                                f"读取正样本图片失败 {file_path}: {e}", exc_info=True
                            )
            if has_detect_images:
                user_content.append(
                    {"type": "text", "text": "下面这些是待检测的图像："}
                )
                for idx, file_path in enumerate(detect_files):
                    file_ext = os.path.splitext(file_path)[1].lower()
                    if file_ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                        try:
                            if not os.path.exists(file_path):
                                if self.logger:
                                    self.logger.error(
                                        f"待检测图片文件不存在: {file_path}"
                                    )
                                continue
                            with open(file_path, "rb") as f:
                                image_data = f.read()
                                base64_image = base64.b64encode(image_data).decode(
                                    "utf-8"
                                )
                            user_content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    },
                                }
                            )
                            if self.logger:
                                self.logger.info(f"待检测图片 {idx+1} 已添加")
                        except Exception as e:
                            if self.logger:
                                self.logger.error(
                                    f"读取待检测图片失败 {file_path}: {e}",
                                    exc_info=True,
                                )
            elif has_detect_video:
                user_content.append(
                    {
                        "type": "text",
                        "text": "下面是按照时间顺序从一段视频中抽取到的图像：",
                    }
                )
                for idx, file_path in enumerate(detect_files):
                    file_ext = os.path.splitext(file_path)[1].lower()
                    if file_ext in (".mp4", ".avi", ".mov", ".mkv"):
                        try:
                            # 从视频文件中抽帧
                            video_frames_result = self._extract_video_frames(file_path)
                            frames = video_frames_result.get("frames", [])
                            frame_paths = video_frames_result.get("frame_paths", [])

                            for frame_b64 in frames:
                                user_content.append(
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/jpeg;base64,{frame_b64}"
                                        },
                                    }
                                )

                            if frame_paths:
                                frame_paths_text = "\n".join(
                                    [
                                        f"- 视频帧{i+1}: {os.path.basename(fp)} (路径: {fp})"
                                        for i, fp in enumerate(frame_paths)
                                    ]
                                )
                                user_content.append(
                                    {
                                        "type": "text",
                                        "text": f"\n视频帧图片文件所在路径：\n{frame_paths_text}\n",
                                    }
                                )

                            if self.logger:
                                self.logger.info(f"视频抽帧完成，共{len(frames)}帧")
                        except Exception as e:
                            if self.logger:
                                self.logger.error(
                                    f"处理视频失败 {file_path}: {e}", exc_info=True
                                )
        elif has_detect_images or has_detect_video:
            if self.logger:
                self.logger.info("检测到只有待检测样本，构建检测消息")
            if has_detect_images:
                for idx, file_path in enumerate(detect_files):
                    file_ext = os.path.splitext(file_path)[1].lower()
                    if file_ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                        try:
                            if not os.path.exists(file_path):
                                if self.logger:
                                    self.logger.error(
                                        f"待检测图片文件不存在: {file_path}"
                                    )
                                continue
                            with open(file_path, "rb") as f:
                                image_data = f.read()
                                base64_image = base64.b64encode(image_data).decode(
                                    "utf-8"
                                )
                            user_content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    },
                                }
                            )
                            if self.logger:
                                self.logger.info(f"待检测图片 {idx+1} 已添加")
                        except Exception as e:
                            if self.logger:
                                self.logger.error(
                                    f"读取待检测图片失败 {file_path}: {e}",
                                    exc_info=True,
                                )
            elif has_detect_video:
                user_content.append(
                    {
                        "type": "text",
                        "text": "下面是按照时间顺序从一段视频中抽取到的图像：",
                    }
                )
                for idx, file_path in enumerate(detect_files):
                    file_ext = os.path.splitext(file_path)[1].lower()
                    if file_ext in (".mp4", ".avi", ".mov", ".mkv"):
                        try:
                            # 从视频文件中抽帧
                            video_frames_result = self._extract_video_frames(file_path)
                            frames = video_frames_result.get("frames", [])
                            frame_paths = video_frames_result.get("frame_paths", [])

                            for frame_b64 in frames:
                                user_content.append(
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/jpeg;base64,{frame_b64}"
                                        },
                                    }
                                )

                            if frame_paths:
                                frame_paths_text = "\n".join(
                                    [
                                        f"- 视频帧{i+1}: {os.path.basename(fp)} (路径: {fp})"
                                        for i, fp in enumerate(frame_paths)
                                    ]
                                )
                                user_content.append(
                                    {
                                        "type": "text",
                                        "text": f"\n视频帧图片文件所在路径：\n{frame_paths_text}\n",
                                    }
                                )

                            if self.logger:
                                self.logger.info(f"视频抽帧完成，共{len(frames)}帧")
                        except Exception as e:
                            if self.logger:
                                self.logger.error(
                                    f"处理视频失败 {file_path}: {e}", exc_info=True
                                )
        elif has_positive_images:
            if self.logger:
                self.logger.info("检测到只有正样本，构建正样本消息")
            user_content.append(
                {"type": "text", "text": "下面这些是没有故障的正样本图像："}
            )
            for idx, file_path in enumerate(positive_files):
                file_ext = os.path.splitext(file_path)[1].lower()
                if file_ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    try:
                        if not os.path.exists(file_path):
                            if self.logger:
                                self.logger.error(f"正样本图片文件不存在: {file_path}")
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
                            self.logger.info(f"正样本图片 {idx+1} 已添加")
                    except Exception as e:
                        if self.logger:
                            self.logger.error(
                                f"读取正样本图片失败 {file_path}: {e}", exc_info=True
                            )
        else:
            for idx, file_path in enumerate(all_files):
                file_ext = os.path.splitext(file_path)[1].lower()
                if file_ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    if self.logger:
                        self.logger.info(
                            f"[{idx+1}/{len(all_files)}] 处理图片文件: {file_path}"
                        )
                    try:
                        if not os.path.exists(file_path):
                            if self.logger:
                                self.logger.error(f"图片文件不存在: {file_path}")
                            continue

                        file_size = os.path.getsize(file_path)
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
                            self.logger.info(
                                f"图片处理完成: 原始大小={file_size} bytes, base64长度={len(base64_image)}"
                            )
                    except Exception as e:
                        if self.logger:
                            self.logger.error(
                                f"读取图片失败 {file_path}: {e}", exc_info=True
                            )
                elif file_ext in (".mp4", ".avi", ".mov", ".mkv"):
                    if self.logger:
                        self.logger.info(
                            f"[{idx+1}/{len(all_files)}] 处理视频文件: {file_path}"
                        )
                    try:
                        user_content.append(
                            {
                                "type": "text",
                                "text": "下面是按照时间顺序从一段视频中抽取到的图像：",
                            }
                        )

                        video_frames_result = self._extract_video_frames(file_path)
                        frames = video_frames_result.get("frames", [])
                        frame_paths = video_frames_result.get("frame_paths", [])

                        for frame_b64 in frames:
                            user_content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{frame_b64}"
                                    },
                                }
                            )

                        if frame_paths:
                            frame_paths_text = "\n".join(
                                [
                                    f"- 视频帧{i+1}: {os.path.basename(fp)} (路径: {fp})"
                                    for i, fp in enumerate(frame_paths)
                                ]
                            )
                            user_content.append(
                                {
                                    "type": "text",
                                    "text": f"\n视频帧图片文件所在路径：\n{frame_paths_text}\n",
                                }
                            )

                        if self.logger:
                            self.logger.info(
                                f"视频抽帧完成，共{len(frames)}帧，已添加到消息内容中"
                            )

                    except Exception as e:
                        if self.logger:
                            self.logger.error(
                                f"处理视频失败 {file_path}: {e}", exc_info=True
                            )
                else:
                    if self.logger:
                        self.logger.warning(
                            f"[{idx+1}/{len(all_files)}] 不支持的文件类型: {file_path} (扩展名: {file_ext})"
                        )

        # 构建记忆整合文本
        memory_text = ""
        short_term_memories = memories.get("short_term", [])[:3]
        long_term_memories = memories.get("long_term", [])[:2]
        all_memories = short_term_memories + long_term_memories
        if self.logger:
            self.logger.info("===== 记忆整合 =====")
            self.logger.info(f"短期记忆数量: {len(short_term_memories)}")
            self.logger.info(f"长期记忆数量: {len(long_term_memories)}")
        if all_memories:
            memory_text = "\n".join(
                [
                    f"- 用户: {mem.get('user_message', '')}"
                    for mem in all_memories
                    if mem.get("user_message")
                ]
            )

        # 添加图片路径文本 方便智能体调用图像放大工具
        image_paths_text = ""
        if all_files:
            image_files = [
                f
                for f in all_files
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
            ]
            if image_files:
                image_paths_text = "\n".join(
                    [
                        f"- 图片{i+1}: 文件名为 {os.path.basename(fp)}，完整路径为 {fp}"
                        for i, fp in enumerate(image_files)
                    ]
                )
                image_paths_text = f"\n可用图片路径（调用crop_and_zoom工具时必须使用完整路径）：\n{image_paths_text}\n\n"
        # 最终的用户消息(包含记忆、图片路径、用户输入)
        if memory_text:
            user_text = (
                f"相关记忆：\n{memory_text}\n\n" f"{image_paths_text}" f"{user_message}"
            )
        else:
            user_text = image_paths_text + user_message

        user_content.append({"type": "text", "text": user_text})

        if len(user_content) == 1 and user_content[0]["type"] == "text":
            messages.append({"role": "user", "content": user_content[0]["text"]})
        else:
            messages.append({"role": "user", "content": user_content})

        if self.logger:
            self.logger.info("===== 模型输入消息构建完成 =====")
            self.logger.info(f"消息总数: {len(messages)}条")
            self.logger.info(
                f"用户内容组成: {[item.get('type') for item in user_content]}"
            )

            # for i, msg in enumerate(messages):
            #     role = msg.get("role", "")
            #     content = msg.get("content", "")
            #     if isinstance(content, str):
            #         content_preview = (
            #             content[:100] + "..." if len(content) > 100 else content
            #         )
            #     elif isinstance(content, list):
            #         content_types = [item.get("type") for item in content]
            #         content_preview = (
            #             f"数组格式，包含{len(content)}个元素，类型: {content_types}"
            #         )
            #         for item in content:
            #             if isinstance(item, str):
            #                 content_preview += (
            #                     f"\n- {item[:100] + '...' if len(item) > 100 else item}"
            #                 )
            #     else:
            #         content_preview = str(type(content))

            #     tool_call_info = (
            #         f", tool_calls={len(msg.get('tool_calls', []))}"
            #         if msg.get("tool_calls")
            #         else ""
            #     )
            #     tool_call_id_info = (
            #         f", tool_call_id={msg.get('tool_call_id', '')[:10]}"
            #         if msg.get("tool_call_id")
            #         else ""
            #     )
            #     self.logger.info(
            #         f"消息{i+1}: role={role}{tool_call_info}{tool_call_id_info}, content={content_preview}"
            #     )

        return messages

    def _call_model(self, messages: List[Dict]) -> Dict:
        """调用 Qwen-VL 模型生成响应（非流式）

        发送构建好的消息列表到Qwen-VL服务，获取模型响应。
        支持工具调用解析，兼容OpenAI标准格式和Qwen自定义格式。
        支持网络异常重试机制。

        Args:
            messages: 构建好的消息列表，包含系统提示词、历史消息和当前用户消息

        Returns:
            Dict: 包含响应内容、finish_reason和工具调用信息的字典
        """
        model_params = getattr(self.config, "AGENT_MODEL_PARAMS", {})
        max_retries = getattr(self.config, "AGENT_MODEL_MAX_RETRIES", 3)
        retry_delay = getattr(self.config, "AGENT_MODEL_RETRY_DELAY", 2)

        for attempt in range(max_retries):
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
                        f"非流式调用模型输入参数: model={params['model']}, max_tokens={params['max_tokens']}, temperature={params['temperature']}"
                    )
                    self.logger.info(f"发送消息数: {len(messages)}")
                    if attempt > 0:
                        self.logger.info(f"重试次数: {attempt}/{max_retries-1}")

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
                        self.logger.info(
                            f"模型完整响应: {json.dumps(result, ensure_ascii=False, indent=2)[:2000]}"
                        )

                    choice = result["choices"][0]
                    message = choice["message"]

                    content = message.get("content", "")

                    if self.logger:
                        self.logger.info(f"模型输出文本结果: {repr(content)}")
                        self.logger.info(f"模型输出内容长度: {len(content)}")

                    result_data = {
                        "finish_reason": choice.get("finish_reason"),
                        "content": content,
                        "message": {
                            "role": "assistant",
                            "content": content,
                        },
                    }

                    tool_call_match = re.search(
                        r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL
                    )
                    if not tool_call_match:
                        tool_call_match = re.search(
                            r"<tool_call>(.*?)</tool_call>", content, re.DOTALL
                        )

                    if tool_call_match:
                        try:
                            tool_call_json = json.loads(tool_call_match.group(1))
                            tool_name = tool_call_json.get("name", "")
                            tool_args = tool_call_json.get("arguments", {})

                            if tool_name:
                                if self.logger:
                                    self.logger.info(
                                        f"解析Qwen格式工具调用: {tool_name}, 参数: {tool_args}"
                                    )

                                result_data["tool_calls"] = [
                                    {
                                        "id": "",
                                        "name": tool_name,
                                        "arguments": tool_args,
                                    }
                                ]
                                result_data["finish_reason"] = "tool_calls"
                                # result_data["content"] = content.replace(
                                #     tool_call_match.group(0), ""
                                # ).strip()
                        except json.JSONDecodeError as e:
                            if self.logger:
                                self.logger.error(f"解析Qwen格式工具调用失败: {e}")

                    if not result_data.get("tool_calls") and message.get("tool_calls"):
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

                    if (
                        not result_data["content"]
                        or result_data["content"].strip() == ""
                    ):
                        result_data["content"] = getattr(
                            self.config,
                            "AGENT_EMPTY_RESPONSE",
                            "呃，Zero走神了@_@，请重新对我说。",
                        )
                        if self.logger:
                            self.logger.warning("模型返回内容为空，使用默认提示语")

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
                    if attempt < max_retries - 1:
                        if self.logger:
                            self.logger.info(f"HTTP错误，等待{retry_delay}秒后重试...")
                        time.sleep(retry_delay)
                        continue
                    return {
                        "finish_reason": "stop",
                        "content": getattr(
                            self.config,
                            "AGENT_EMPTY_RESPONSE",
                            "呃，Zero走神了@_@，请重新对我说。",
                        ),
                    }

            except Exception as e:
                if self.logger:
                    self.logger.error(f"模型调用异常: {e}", exc_info=True)
                if attempt < max_retries - 1:
                    if self.logger:
                        self.logger.info(f"网络异常，等待{retry_delay}秒后重试...")
                    time.sleep(retry_delay)
                    continue
                return {
                    "finish_reason": "stop",
                    "content": getattr(
                        self.config,
                        "AGENT_ERROR_RESPONSE",
                        "抱歉，我暂时无法回答，请稍后再试。",
                    ),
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
                self.logger.info(
                    f"非流式工具调用: model={params['model']}, messages={len(messages)}"
                )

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
                            tool_calls.append(
                                {
                                    "id": tc.get("id", ""),
                                    "name": tc["function"]["name"],
                                    "arguments": args,
                                }
                            )
                        result_data["tool_calls"] = tool_calls
                        result_data["finish_reason"] = "tool_calls"

                    tool_call_match = re.search(
                        r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL
                    )
                    if tool_call_match and not result_data["tool_calls"]:
                        try:
                            tool_call_json = json.loads(tool_call_match.group(1))
                            tool_name = tool_call_json.get("name", "")
                            tool_args = tool_call_json.get("arguments", {})

                            if tool_name:
                                if self.logger:
                                    self.logger.info(
                                        f"解析Qwen格式工具调用(非流式): {tool_name}, 参数: {tool_args}"
                                    )

                                result_data["tool_calls"] = [
                                    {
                                        "id": "",
                                        "name": tool_name,
                                        "arguments": tool_args,
                                    }
                                ]
                                result_data["finish_reason"] = "tool_calls"
                                result_data["content"] = content.replace(
                                    tool_call_match.group(0), ""
                                ).strip()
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
                        except Exception:
                            tc["arguments"] = {}
                        parsed_tool_calls.append(tc)

                if not parsed_tool_calls and full_content:
                    tool_call_match = re.search(
                        r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
                        full_content,
                        re.DOTALL,
                    )
                    if not tool_call_match:
                        tool_call_match = re.search(
                            r"<tool_call>(.*?)</tool_call>", full_content, re.DOTALL
                        )

                    if tool_call_match:
                        try:
                            tool_call_json = json.loads(tool_call_match.group(1))
                            tool_name = tool_call_json.get("name", "")
                            tool_args = tool_call_json.get("arguments", {})

                            if tool_name:
                                if self.logger:
                                    self.logger.info(
                                        f"解析Qwen格式工具调用(流式): {tool_name}, 参数: {tool_args}"
                                    )

                                parsed_tool_calls = [
                                    {
                                        "id": "",
                                        "name": tool_name,
                                        "arguments": tool_args,
                                    }
                                ]
                                finish_reason = "tool_calls"

                                full_content = full_content.replace(
                                    tool_call_match.group(0), ""
                                ).strip()
                        except json.JSONDecodeError as e:
                            if self.logger:
                                self.logger.error(
                                    f"解析Qwen格式工具调用失败(流式): {e}, content={repr(full_content)}"
                                )

                if parsed_tool_calls and finish_reason != "tool_calls":
                    if self.logger:
                        self.logger.info(
                            f"检测到工具调用但finish_reason不是tool_calls，强制修改为tool_calls"
                        )
                    finish_reason = "tool_calls"

                if total_content_len == 0 and collect_tool_calls:
                    if self.logger:
                        self.logger.warning(
                            "流式调用返回空内容，尝试非流式调用获取工具调用"
                        )

                    non_stream_result = self._call_model(messages)
                    if non_stream_result:
                        full_content = non_stream_result.get("content", "")
                        parsed_tool_calls = non_stream_result.get("tool_calls", [])
                        finish_reason = non_stream_result.get("finish_reason", "stop")
                        total_content_len = len(full_content)

                        if self.logger:
                            self.logger.info(
                                f"非流式调用结果: content_length={total_content_len}, tool_calls={len(parsed_tool_calls)}, finish_reason={finish_reason}"
                            )

                        if full_content:
                            yield {
                                "type": "content",
                                "data": full_content,
                            }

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
                        self.logger.error(
                            f"消息{i+1}: role={role}, has_tool_calls={has_tool_calls}, has_tool_call_id={has_tool_call_id}"
                        )
                empty_response = getattr(
                    self.config,
                    "AGENT_EMPTY_RESPONSE",
                    "呃，Zero走神了@_@，请重新对我说。",
                )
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
            yield {
                "type": "error",
                "data": getattr(
                    self.config,
                    "AGENT_ERROR_RESPONSE",
                    "抱歉，我暂时无法回答，请稍后再试。",
                ),
            }

    def reason(
        self,
        user_message: str,
        positive_files: List[str] = None,
        detect_files: List[str] = None,
        session_id: str = None,
        history: List[Dict] = None,
    ) -> Dict[str, Any]:
        """执行推理流程（非流式）- ReAct 主循环

        实现标准的ReAct智能体执行范式：
        1. 搜索相关记忆（短期记忆+长期记忆）
        2. 构建模型输入消息（支持Few-shot正样本）
        3. 调用模型生成响应
        4. 检测工具调用，执行工具并获取结果
        5. 将工具结果追加到消息列表，继续循环
        6. 直到模型输出最终答案或达到最大轮次

        Args:
            user_message: 用户消息文本
            positive_files: 用户上传的正样本文件列表
            detect_files: 用户上传的待检测文件列表
            session_id: 会话ID
            history: 历史对话记录

        Returns:
            Dict: 推理结果，包含success状态、response响应内容、action类型和data数据
        """
        try:
            positive_files = positive_files or []
            detect_files = detect_files or []

            if self.logger:
                self.logger.info(
                    f"正样本文件数: {len(positive_files)}, 待检测文件数: {len(detect_files)}"
                )

            # 根据用户消息查询相关记忆（短期记忆+长期记忆）
            relevant_memories = self.tool_executor.search_tool.search_memory(
                user_message, limit=5
            )

            # 构建 OpenAI 格式的消息列表，包含系统提示词、历史消息和当前用户消息
            messages = self._build_messages(
                user_message,
                positive_files,
                detect_files,
                relevant_memories,
                history,
            )

            # 执行 ReAct 主循环，最多循环max_react_steps轮，防止无限循环
            start_step = 0
            for step in range(start_step, self.max_react_steps):
                if self.logger:
                    self.logger.info(f"===== ReAct 第 {step+1} 轮开始 =====")

                # 调用模型获取响应（非流式）
                response = self._call_model(messages)

                finish_reason = response.get("finish_reason", "unknown")

                if self.logger:
                    self.logger.info(
                        f"模型响应完成, finish_reason={finish_reason}, content_length={len(response.get('content', ''))}"
                    )

                # 模型给出完整回答（finish_reason为"stop"），返回最终结果
                if finish_reason == "stop":
                    if self.logger:
                        self.logger.info("模型直接给出最终回答，结束推理")

                    return {
                        "success": True,
                        "response": response.get("content", ""),
                        "action": "chat",
                        "data": {"memories": relevant_memories},
                    }

                # 模型需要工具调用（finish_reason为"tool_calls"）
                if finish_reason == "tool_calls":
                    tool_calls = response.get("tool_calls", [])

                    if self.logger:
                        self.logger.info(f"检测到工具调用，共{len(tool_calls)}个工具")
                        for tc in tool_calls:
                            self.logger.info(
                                f"  工具: {tc.get('name')}, 参数: {tc.get('arguments')}"
                            )

                    # 将模型的工具调用消息追加到消息列表
                    messages.append(response.get("message"))

                    # 遍历并执行每个工具调用
                    for tool_idx, tool_call in enumerate(tool_calls):
                        tool_name = tool_call.get("name", "")
                        tool_args = tool_call.get("arguments", {})
                        tool_call_id = tool_call.get("id", "")

                        if self.logger:
                            self.logger.info(
                                f"[{tool_idx+1}/{len(tool_calls)}] 执行工具调用: {tool_name}"
                            )
                            self.logger.info(
                                f"  参数: {json.dumps(tool_args, ensure_ascii=False)}"
                            )
                            self.logger.info(f"  tool_call_id: {tool_call_id}")

                        # 执行工具调用，优先判断是否为技能
                        if self.skill_manager.get_skill(tool_name):
                            tool_result = self.skill_manager.execute_skill(
                                tool_name, tool_args
                            )
                        else:
                            tool_result = self.tool_executor.run_tool(
                                tool_name, tool_args
                            )

                        if self.logger:
                            self.logger.info(
                                f"工具执行结果: success={tool_result.get('success')}"
                            )
                            if "error" in tool_result:
                                self.logger.info(
                                    f"  error: {tool_result.get('error', '')}"
                                )
                            if "message" in tool_result:
                                self.logger.info(
                                    f"  message: {tool_result.get('message', '')}"
                                )
                            if "original_size" in tool_result:
                                self.logger.info(
                                    f"  original_size: {tool_result.get('original_size')}"
                                )
                            if "crop_region" in tool_result:
                                self.logger.info(
                                    f"  crop_region: {tool_result.get('crop_region')}"
                                )
                            if "cropped_size" in tool_result:
                                self.logger.info(
                                    f"  cropped_size: {tool_result.get('cropped_size')}"
                                )
                            if "zoomed_size" in tool_result:
                                self.logger.info(
                                    f"  zoomed_size: {tool_result.get('zoomed_size')}"
                                )
                            if "zoom_factor" in tool_result:
                                self.logger.info(
                                    f"  zoom_factor: {tool_result.get('zoom_factor')}"
                                )
                            if "results" in tool_result:
                                results = tool_result.get("results", [])
                                self.logger.info(f"  results数量: {len(results)}")
                                for i, r in enumerate(results[:3]):
                                    title = r.get("title", "")
                                    url = r.get("url", "")
                                    content_preview = (
                                        r.get("content", "")[:100]
                                        if isinstance(r.get("content"), str)
                                        else str(r.get("content"))[:100]
                                    )
                                    self.logger.info(
                                        f"    结果{i+1}: title={title}, url={url}, content={content_preview}..."
                                    )
                            if "total" in tool_result:
                                self.logger.info(f"  total: {tool_result.get('total')}")
                            full_result_str = json.dumps(
                                tool_result, ensure_ascii=False, default=str
                            )
                            if len(full_result_str) < 2000:
                                self.logger.info(f"  完整结果: {full_result_str}")
                            else:
                                self.logger.info(
                                    f"  完整结果(前2000字符): {full_result_str[:2000]}..."
                                )

                        observation = json.dumps(tool_result, ensure_ascii=False)

                        # 将工具执行结果（observation）追加到消息列表
                        # 如果工具返回了放大后的图像（image_base64），需要将其作为图像消息传递给模型
                        if tool_result.get("success") and tool_result.get(
                            "image_base64"
                        ):
                            if self.logger:
                                self.logger.info(
                                    f"工具返回了放大后的图像，将其添加到消息列表中"
                                )

                            tool_message_content = [
                                {"type": "text", "text": observation}
                            ]

                            image_base64 = tool_result.get("image_base64", "")
                            if image_base64:
                                tool_message_content.append(
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/jpeg;base64,{image_base64}"
                                        },
                                    }
                                )

                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call_id,
                                    "content": tool_message_content,
                                }
                            )
                        else:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call_id,
                                    "content": observation,
                                }
                            )

                    # 继续下一轮循环，让模型基于工具结果继续推理
                    if self.logger:
                        self.logger.info("工具调用完成，继续下一轮推理")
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
                "response": getattr(
                    self.config,
                    "AGENT_ERROR_RESPONSE",
                    "抱歉，我遇到了一些问题，请稍后再试。",
                ),
            }

    # 执行推理流程（流式）- ReAct 主循环
    def reason_stream(
        self,
        user_message: str,
        positive_files: List[str] = None,
        detect_files: List[str] = None,
        session_id: str = None,
        history: List[Dict] = None,
    ) -> Generator[str, None, None]:
        """执行推理流程（流式）- ReAct 主循环

        实现标准的ReAct智能体执行范式，支持流式输出：
        1. 搜索相关记忆（短期记忆+长期记忆）
        2. 构建模型输入消息（支持Few-shot正样本）
        3. 调用模型生成响应（流式）
        4. 检测工具调用，执行工具并获取结果
        5. 将工具结果追加到消息列表，继续循环
        6. 直到模型输出最终答案或达到最大轮次

        Args:
            user_message: 用户消息文本
            positive_files: 用户上传的正样本文件列表
            detect_files: 用户上传的待检测文件列表
            session_id: 会话ID
            history: 历史对话记录

        Yields:
            str: 流式输出的内容，包括文本响应、工具调用标记、状态更新等
        """
        try:
            if self.logger:
                self.logger.info(
                    "==================== 智能体React流式推理流程开始 ====================="
                )
                self.logger.info(f"会话ID: {session_id}")
                self.logger.info(f"用户输入消息: {user_message}")

            # 绑定会话ID到工具执行器，用于后续工具调用
            self.tool_executor.set_session_id(session_id)

            # 获取用户上传文件信息
            positive_files = positive_files or []
            detect_files = detect_files or []
            all_files = positive_files + detect_files
            if self.logger:
                self.logger.info(
                    f"正样本文件数: {len(positive_files)}, 待检测文件数: {len(detect_files)}"
                )
                if all_files:
                    self.logger.info("上传文件列表信息：")
                    for f in all_files:
                        if os.path.exists(f):
                            file_size = os.path.getsize(f)
                            self.logger.info(f"文件存在: {f}, 大小: {file_size} bytes")
                        else:
                            self.logger.error(f"文件不存在: {f}")

            # 根据用户消息查询相关记忆（短期记忆+长期记忆）
            relevant_memories = self.tool_executor.search_tool.search_memory(
                user_message, limit=5
            )
            if self.logger:
                self.logger.info(
                    f"搜索到相关记忆: {len(relevant_memories.get('short_term', []))}条短期记忆, {len(relevant_memories.get('long_term', []))}条长期记忆"
                )
                for i, mem in enumerate(relevant_memories.get("short_term", [])):
                    self.logger.info(f"短期记忆{i+1}: {mem.get('user_message', '')}")
                for i, mem in enumerate(relevant_memories.get("long_term", [])):
                    self.logger.info(f"长期记忆{i+1}: {mem.get('user_message', '')}")

            # 构建 OpenAI 格式的消息列表
            messages = self._build_messages(
                user_message,
                positive_files,
                detect_files,
                relevant_memories,
                history,
            )

            if self.logger:
                self.logger.info(f"构建模型输入消息总数: {len(messages)}条")
                for i, msg in enumerate(messages):
                    role = msg.get("role", "")
                    content_type = type(msg.get("content"))
                    self.logger.info(f"消息{i+1}: role={role} type={content_type}")
                    if isinstance(msg.get("content"), str):
                        self.logger.info(f"消息{i+1}: {msg.get('content')}")
                    else:
                        content_list = msg.get("content")
                        for item in content_list:
                            if item.get("type", None) == "text":
                                self.logger.info(f"消息{i+1}: {item.get('text')}")
                            else:
                                self.logger.info(f"消息{i+1}: {item.get('type')}")

            # 执行 ReAct 主循环，最多循环max_react_steps轮
            start_step = 0
            for step in range(start_step, self.max_react_steps):
                if self.logger:
                    self.logger.info(f"===== ReAct 第 {step+1} 轮 =====")
                    self.logger.info(f"当前消息数: {len(messages)}")
                    for i, msg in enumerate(messages):
                        role = msg.get("role", "")
                        content_preview = (
                            str(msg.get("content", ""))[:50]
                            if isinstance(msg.get("content"), str)
                            else f"[{type(msg.get('content')).__name__}]"
                        )
                        tool_call_info = (
                            f", tool_calls={len(msg.get('tool_calls', []))}"
                            if msg.get("tool_calls")
                            else ""
                        )
                        tool_call_id_info = (
                            f", tool_call_id={msg.get('tool_call_id', '')[:10]}"
                            if msg.get("tool_call_id")
                            else ""
                        )
                        self.logger.info(
                            f"消息{i+1}: role={role}, content={content_preview}{tool_call_info}{tool_call_id_info}"
                        )

                # 重置响应缓冲区和工具调用状态
                response_buffer = ""
                finish_reason = None
                tool_calls = []

                # 调用模型生成流式响应
                for chunk in self._call_model_stream(messages, collect_tool_calls=True):
                    if chunk["type"] == "content":
                        # 立即输出内容，实现打字机效果
                        response_buffer += chunk["data"]
                        yield chunk["data"]
                    elif chunk["type"] == "finish":
                        # 处理finish事件，获取工具调用信息
                        finish_reason = chunk.get("finish_reason")
                        tool_calls = chunk.get("tool_calls", [])
                        full_content = chunk.get("full_content", response_buffer)
                        if self.logger:
                            self.logger.info(
                                f"finish事件: finish_reason={finish_reason}, tool_calls数量={len(tool_calls)}, full_content长度={len(full_content)}"
                            )
                            if tool_calls:
                                self.logger.info(
                                    f"工具调用详情: {json.dumps(tool_calls, ensure_ascii=False)}"
                                )
                    elif chunk["type"] == "error":
                        # 处理错误事件
                        yield chunk["data"]
                        return
                if self.logger:
                    self.logger.info(f"模型响应长度: {len(response_buffer)} 字符")
                    self.logger.info(f"finish_reason: {finish_reason}")
                    self.logger.info(f"工具调用数: {len(tool_calls)}")
                    self.logger.info(f"full_content: {repr(full_content[:200])}")

                # 模型返回空内容时的重试逻辑（不带工具信息配置再输入给qwen-vl，因为vllm部署流式+工具调用有返回空内容的bug）
                if not response_buffer.strip() and finish_reason == "stop":
                    if self.logger:
                        self.logger.warning(
                            "模型返回空内容，重试一次不带工具配置的流式调用"
                        )

                    response_buffer = ""
                    finish_reason = None
                    tool_calls = []
                    for chunk in self._call_model_stream(
                        messages, collect_tool_calls=False
                    ):
                        if chunk["type"] == "content":
                            # 立即输出内容，实现打字机效果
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

                # 工具调用处理
                detected_tool_calls = []
                assistant_content = response_buffer
                tool_call_tag = getattr(
                    self.config, "AGENT_TOOL_CALL_TAG", "<tool_call>"
                )
                tool_call_matches = re.findall(
                    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
                    response_buffer,
                    re.DOTALL,
                )
                if not tool_call_matches:
                    tool_call_matches = re.findall(
                        r"<tool_call>(.*?)</tool_call>", response_buffer, re.DOTALL
                    )
                for tc_match in tool_call_matches:
                    try:
                        tool_call_json = json.loads(tc_match)
                        tool_name = tool_call_json.get("name", "")
                        tool_args = tool_call_json.get("arguments", {})

                        if tool_name:
                            if self.logger:
                                self.logger.info(
                                    f"从响应文本中解析到Qwen格式工具调用: {tool_name}, 参数: {tool_args}"
                                )

                            detected_tool_calls.append(
                                {
                                    "id": "",
                                    "name": tool_name,
                                    "arguments": tool_args,
                                }
                            )
                    except json.JSONDecodeError as e:
                        if self.logger:
                            self.logger.error(f"解析Qwen格式工具调用失败: {e}")
                if not detected_tool_calls and tool_calls:
                    if self.logger:
                        self.logger.info(
                            f"从finish事件中获取工具调用: {len(tool_calls)}个"
                        )
                    detected_tool_calls = tool_calls
                if detected_tool_calls:
                    formatted_tool_calls = []
                    for tc in detected_tool_calls:
                        name = tc.get("name", "")
                        tc_id = tc.get(
                            "id",
                            f"call_{hashlib.md5(f'{name}_{time.time()}'.encode()).hexdigest()[:12]}",
                        )
                        formatted_tool_calls.append(
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(
                                        tc.get("arguments", {}), ensure_ascii=False
                                    ),
                                },
                            }
                        )

                    assistant_msg = {
                        "role": "assistant",
                        "content": assistant_content,
                        "tool_calls": formatted_tool_calls,
                    }
                    messages.append(assistant_msg)

                    if self.logger:
                        self.logger.info(f"===== 检测到工具调用，开始执行 =====")
                        self.logger.info(f"工具调用数量: {len(formatted_tool_calls)}")
                        for ftc in formatted_tool_calls:
                            self.logger.info(
                                f"  工具: {ftc['function']['name']}, call_id={ftc['id']}"
                            )

                    # 打字机效果已输出思考内容，此处不再重复输出

                    for tool_idx, formatted_tc in enumerate(formatted_tool_calls):
                        tool_name = formatted_tc["function"]["name"]
                        tool_args_str = formatted_tc["function"]["arguments"]
                        tool_call_id = formatted_tc["id"]

                        try:
                            tool_args = json.loads(tool_args_str)
                        except:
                            tool_args = {}

                        if self.logger:
                            self.logger.info(
                                f"===== [{tool_idx+1}/{len(formatted_tool_calls)}] 执行工具调用 ====="
                            )
                            self.logger.info(f"工具名称: {tool_name}")
                            self.logger.info(
                                f"工具参数: {json.dumps(tool_args, ensure_ascii=False)}"
                            )
                            self.logger.info(f"tool_call_id: {tool_call_id}")

                        tool_call_data = [{"name": tool_name, "arguments": tool_args}]
                        yield f"[TOOL_CALL]{json.dumps(tool_call_data, ensure_ascii=False)}[/TOOL_CALL]"
                        # 优先判断是否为技能，是则走技能执行；否则走原子工具
                        if self.skill_manager.get_skill(tool_name):
                            tool_result = self.skill_manager.execute_skill(
                                tool_name, tool_args
                            )
                        else:
                            tool_result = self.tool_executor.run_tool(
                                tool_name, tool_args
                            )
                        if self.logger:
                            self.logger.info(f"===== 工具执行结果 =====")
                            self.logger.info(f"工具名称: {tool_name}")
                            self.logger.info(f"执行成功: {tool_result.get('success')}")
                            self.logger.info(
                                f"返回消息: {tool_result.get('message', '')}"
                            )
                            if "processed_content" in tool_result:
                                pc = tool_result.get("processed_content", [])
                                self.logger.info(f"processed_content数量: {len(pc)}")
                                for item in pc:
                                    self.logger.info(f"  类型: {item.get('type')}")
                                    if item.get("type") == "text":
                                        self.logger.info(
                                            f"    文本: {item.get('text', '')[:50]}..."
                                        )
                                    elif item.get("type") == "image_url":
                                        self.logger.info(
                                            f"    图片URL长度: {len(item.get('image_url', {}).get('url', ''))}"
                                        )

                        if tool_result.get("success"):
                            if self.logger:
                                self.logger.info("工具执行成功，继续推理")
                            observation = json.dumps(tool_result, ensure_ascii=False)
                            yield f"[OBSERVATION]{observation}[/OBSERVATION]"
                        else:
                            if self.logger:
                                self.logger.error(
                                    f"工具执行失败: {tool_result.get('message', '未知错误')}"
                                )
                            observation = json.dumps(tool_result, ensure_ascii=False)
                            yield f"[OBSERVATION]{observation}[/OBSERVATION]"

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": observation,
                            }
                        )
                    if self.logger:
                        self.logger.info("所有工具调用完成，继续下一轮推理")

                    # 检查是否超过最大推理次数
                    if step + 1 >= self.max_react_steps:
                        if self.logger:
                            self.logger.info("已达到最大推理次数，强制生成最终回答")
                        final_messages = messages + [
                            {
                                "role": "user",
                                "content": "请基于以上信息，直接给出最终的回答",
                            }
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
                            self.logger.info(
                                "==================== 智能体流式推理流程结束(超出最大推理次数，强制生成最终回答) ====================="
                            )
                        return
                    # 工具调用结束 继续下一轮React循环
                    continue

                # 没有工具调用时，检查是否有内容输出（打字机效果已在流式处理时输出）
                clean_response = re.sub(
                    r"<tool_call>[\s\S]*?</tool_call>", "", response_buffer
                ).strip()

                # 最终输出为空时 进行特殊处理
                if len(clean_response) == 0:
                    # 上一轮是否进行了工具调用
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
                                    self.logger.error(
                                        f"解析工具响应失败: {e}, content={msg.get('content', '')[:100]}"
                                    )
                    # 上一轮进行了工具调用 但是最终输出为空
                    if last_tool_result:
                        if self.logger:
                            self.logger.info(
                                "模型回复为空，但有工具执行结果，调用模型生成最终回答"
                            )
                        final_messages = messages + [
                            {
                                "role": "user",
                                "content": "请基于以上工具执行结果，直接给出最终的回答",
                            }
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
                    else:
                        response_buffer = "呃，Zero走神了@_@，请重新对我说。"
                        for char in response_buffer:
                            yield char

                if self.logger:
                    self.logger.info(
                        "==================== 智能体流式推理流程结束 ====="
                    )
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
                self.logger.info("==================== 智能体流式推理流程结束 =====")

        except Exception as e:
            if self.logger:
                self.logger.error(f"推理引擎异常: {e}", exc_info=True)
            yield "抱歉，Zero遇到了一些问题，请稍后再试。"
