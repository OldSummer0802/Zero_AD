#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen-VL 多模态大模型服务调用模块

本模块封装了 Qwen-VL（通义千问多模态）大模型的调用接口，
提供异常检测、描述生成、内容生成和格式转换等多种视觉-语言能力。

主要功能：
    1. 异常检测（detect_abnormality）：分析图片是否存在异常
    2. 描述生成（get_abnormal_description）：为异常区域生成自然语言描述
    3. 内容生成（generate_content）：生成笑话、故事、成语典故等文本内容
    4. 格式转换（convert_to_grounding_prompt）：将用户描述转换为 Grounding DINO 格式

技术实现：
    - 使用 OpenAI 兼容的 HTTP 接口调用 Qwen-VL 服务
    - 图片采用 base64 编码方式传输
    - 支持从本地文件加载自定义提示词模板
    - 提供兜底转换机制，确保服务可用性

接口规范：
    - 服务地址：http://{host}:{port}/v1
    - 接口路径：/chat/completions（OpenAI 兼容格式）
    - 模型名称：qwen3-vl
    - 图片传输格式：data:image/jpeg;base64,{base64_string}
"""

import os
import requests
import base64
import json
import re
import traceback
from typing import Optional, Dict, Any, List


class QwenVLService:
    """Qwen-VL 多模态大模型服务类

    封装了 Qwen-VL 模型的各种调用接口，提供统一的多模态能力服务。
    支持异常检测、描述生成、内容生成和格式转换四大功能。

    服务调用方式：
        通过 OpenAI 兼容的 REST API 接口调用，使用 HTTP POST 请求发送 JSON 格式数据。
        图片以 base64 编码方式嵌入到请求消息中，与文本一起发送给模型。

    属性：
        config: 系统配置对象
        logger: 日志记录器对象
        base_url: Qwen-VL 服务的基础 URL（OpenAI 兼容接口）
        model_name: 使用的模型名称
        timeout: 请求超时时间（秒）
        prompts_dir: 提示词模板文件目录
    """

    def __init__(self, config=None, logger=None):
        """初始化 Qwen-VL 服务

        Args:
            config: 配置对象，需包含以下属性：
                - QWEN_VL_HOST: Qwen-VL 服务主机地址
                - QWEN_VL_PORT: Qwen-VL 服务端口号
                - QWEN_VL_TIMEOUT: 请求超时时间（秒）
                - PROMPTS_DIR: 提示词模板文件目录
            logger: 日志对象，用于记录服务调用日志
        """
        self.config = config
        self.logger = logger
        if config:
            # 从配置中读取服务地址和参数
            self.base_url = f"http://{config.QWEN_VL_HOST}:{config.QWEN_VL_PORT}/v1"
            self.model_name = "qwen3-vl"
            self.timeout = config.QWEN_VL_TIMEOUT
            self.prompts_dir = config.PROMPTS_DIR
        else:
            # 使用默认配置
            self.base_url = "http://localhost:8000/v1"
            self.model_name = "qwen3-vl"
            self.timeout = 60
            self.prompts_dir = "./prompts"

    def _load_prompt(self, prompt_name: str) -> str:
        """从 prompts 文件夹加载提示词模板

        优先从本地文件加载自定义提示词模板，如果文件不存在或加载失败则返回空字符串，
        由调用方提供默认模板。

        Args:
            prompt_name: 提示词文件名（不含 .txt 扩展名）

        Returns:
            提示词模板内容字符串，如果加载失败则返回空字符串
        """
        prompt_path = os.path.join(self.prompts_dir, f"{prompt_name}.txt")
        if os.path.exists(prompt_path):
            try:
                with open(prompt_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"加载提示词失败 {prompt_path}: {e}")
        return ""

    def encode_image(self, image_path: str) -> str:
        """将图片文件编码为 base64 字符串

        Qwen-VL 接口要求图片以 base64 编码的方式嵌入到请求中，
        格式为 data:image/jpeg;base64,{base64_string}

        Args:
            image_path: 图片文件的本地路径

        Returns:
            base64 编码的图片数据字符串（不含 data:image/jpeg;base64, 前缀）
        """
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    # 普通模式-调用qwen-vl进行异常检测（两阶段处理）
    def detect_abnormality(
        self, image_path: str, description: str = ""
    ) -> Dict[str, Any]:
        """调用 Qwen-VL 进行异常检测（两阶段处理）

        第一阶段：让Qwen-VL输出对当前待检测图片的描述
        第二阶段：将输出的描述再输入到Qwen-VL，让Qwen-VL进行相关异常信息的提取

        分析输入图片，判断是否存在异常情况，并返回异常检测结果。
        这是故障检测系统中二次判定的核心环节，用于对 Patchcore 和 Grounding DINO
        检测结果处于模糊区间的图片进行最终判定。

        Args:
            image_path: 待检测图片的本地路径
            description: 异常描述文本，用于指导模型关注特定类型的异常

        Returns:
            检测结果字典，包含：
                - success: 是否调用成功
                - is_abnormal: 是否检测到异常
                - confidence: 置信度（0-1之间）
                - bboxes: 检测到的异常区域边界框列表（归一化1000x1000坐标系）
                - description: 异常描述文本
                - error: 错误信息（失败时）
        """
        if self.logger:
            self.logger.info(
                f"普通模式-Qwen-VL：开始检测图片 {os.path.basename(image_path)}"
            )

        image_b64 = self.encode_image(image_path)

        # ===== 第一阶段：获取图片描述 =====
        if self.logger:
            self.logger.info("普通模式-Qwen-VL故障检测：第一阶段 - 获取图片描述")

        desc_template = self._load_prompt("qwen_vl_detect")

        desc_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": desc_template},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            }
        ]

        try:
            desc_response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": desc_messages,
                    "max_tokens": 1024,
                    "temperature": 0.3,
                },
                timeout=self.timeout,
            )

            if desc_response.status_code != 200:
                if self.logger:
                    self.logger.error(
                        f"普通模式-Qwen-VL第一阶段失败: HTTP {desc_response.status_code}"
                    )
                return {
                    "success": False,
                    "error": f"HTTP {desc_response.status_code}: {desc_response.text}",
                }

            desc_result = desc_response.json()
            image_description = desc_result["choices"][0]["message"]["content"]

            if self.logger:
                self.logger.info(
                    f"普通模式-Qwen-VL故障检测：图片描述获取成功 ={image_description}"
                )

            # ===== 第二阶段：提取异常信息 =====
            if self.logger:
                self.logger.info("普通模式-Qwen-VL故障检测：第二阶段 - 提取异常信息")

            extract_template = self._load_prompt("qwen_vl_extract")

            extract_prompt = extract_template.replace(
                "{description}", image_description
            ).replace("{abnormal_type}", description if description else "异常，故障，缺陷")

            extract_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": extract_prompt},
                    ],
                }
            ]

            extract_response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": extract_messages,
                    "max_tokens": 1024,
                    "temperature": 0.1,
                },
                timeout=self.timeout,
            )

            if extract_response.status_code == 200:
                extract_result = extract_response.json()
                content = extract_result["choices"][0]["message"]["content"]
                if self.logger:
                    self.logger.info(
                        f"普通模式-Qwen-VL故障检测：第二阶段原始响应 ={content}"
                    )
                parsed_result = self._parse_detection_result(content)

                if self.logger:
                    self.logger.info(
                        f"普通模式-Qwen-VL故障检测，异常信息提取结果 ={parsed_result}"
                    )
                    self.logger.info(
                        f"普通模式-Qwen-VL故障检测判定：{os.path.basename(image_path)} - {'异常' if parsed_result.get('is_abnormal') else '正常'}"
                    )
                return parsed_result
            else:
                if self.logger:
                    self.logger.error(
                        f"普通模式-Qwen-VL故障检测：第二阶段失败: HTTP {extract_response.status_code}"
                    )
                return {
                    "success": False,
                    "error": f"HTTP {extract_response.status_code}: {extract_response.text}",
                }

        except Exception as e:
            if self.logger:
                self.logger.error(
                    f"普通模式-Qwen-VL故障检测发生异常: {traceback.format_exc()}"
                )
            return {"success": False, "error": str(e)}

    # 普通模式-调用qwen-vl获取异常图像的具体文本描述
    def get_abnormal_description(self, image_path: str, bbox_str: str = "") -> str:
        """获取异常图像的详细描述

        针对已判定为异常的图片，调用 Qwen-VL 生成详细的异常原因自然语言描述，
        说明异常的类型和位置。

        Args:
            image_path: 异常图片的本地路径
            bbox_str: 异常区域坐标的 JSON 字符串
                      （归一化1000x1000坐标系，格式如 "[[x1,y1,x2,y2], ...]"）

        Returns:
            异常描述文本，如果调用失败则返回错误信息
        """
        # 加载描述生成提示词模板，失败则使用内置默认模板
        template = self._load_prompt("qwen_vl_description")

        # 填充提示词模板
        full_prompt = template.format(bboxes=bbox_str if bbox_str else "[]")

        # 将图片编码为 base64 格式
        image_b64 = self.encode_image(image_path)

        # 构造多模态消息
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": full_prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}",
                        },
                    },
                ],
            }
        ]

        try:
            # 调用 Qwen-VL 服务生成描述
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": 512,
                    "temperature": 0.5,  # 中等温度，平衡创造性和准确性
                },
                timeout=self.timeout,
            )

            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                return f"获取描述失败: HTTP {response.status_code}"

        except Exception as e:
            return f"获取描述失败: {str(e)}"

    # 调用qwen-vl生成指定类别的文本内容
    def generate_content(self, content_type: str = "joke") -> str:
        """生成文本内容（笑话/典故/故事等）

        调用 Qwen-VL 生成各种类型的文本内容，用于在检测等待过程中展示给用户，
        提升用户体验。支持的内容类型包括笑话、历史故事、成语典故等。

        Args:
            content_type: 内容类型，可选值：
                - "joke": 笑话
                - "story": 历史典故或小故事
                - "idiom": 成语典故

        Returns:
            生成的内容文本，如果调用失败则返回错误信息
        """
        # 加载对应类型的提示词模板
        # 使用内置的默认提示词
        templates = {
            "joke": "给出一个简短有趣的笑话。",
            "story": "给出一个简短的历史典故或有趣的小故事，大约100-200字。",
            "idiom": "给出一个成语典故，包括成语含义、出处和相关故事，大约100-200字。",
            "quote": "给出一个名人名言，包括内容和来源。",
            "figure": "介绍一个著名的名人，包括其生平、贡献和影响。大约100-200字。",
        }
        template = templates.get(content_type, templates["joke"])

        # 构造纯文本消息（不需要图片）
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": template,
                    }
                ],
            }
        ]

        try:
            # 调用 Qwen-VL 生成内容
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": 512,
                    "temperature": 0.8,  # 较高温度，增加内容的多样性和趣味性
                },
                timeout=self.timeout,
            )

            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                return f"生成失败: HTTP {response.status_code}"

        except Exception as e:
            return f"生成失败: {str(e)}"

    # 普通模式-将用户输入的异常描述转换为 Grounding DINO 要求的格式
    def convert_to_grounding_prompt(self, user_description: str) -> str:
        """将用户输入的异常描述转换为 Grounding DINO 要求的格式

        Grounding DINO 目标检测模型对提示词格式有特定要求：
        - 必须是英文单词或短语（单词间用空格分隔，不能用下划线）
        - 多个物体类别之间用 ". "（点加空格）分割
        - 最后以点结束

        例如：输入"裂纹、划痕、腐蚀" -> 输出"crack. scratch. corrosion."

        Args:
            user_description: 用户输入的异常描述（可能是中文或其他语言）

        Returns:
            转换后的 Grounding DINO 格式提示词（英文，符合格式要求）
        """
        # 加载格式转换提示词模板
        template = self._load_prompt("qwen_vl_grounding_format")

        # 填充提示词模板
        full_prompt = template.format(description=user_description)

        # 构造消息
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": full_prompt,
                    }
                ],
            }
        ]

        try:
            # 调用 Qwen-VL 进行格式转换
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": 128,
                    "temperature": 0.1,  # 低温度，确保格式的准确性
                },
                timeout=self.timeout,
            )

            if response.status_code == 200:
                result = response.json()
                grounding_prompt = result["choices"][0]["message"]["content"].strip()

                # 后处理：确保以点结尾
                if not grounding_prompt.endswith("."):
                    grounding_prompt += "."

                if self.logger:
                    self.logger.info(
                        f"普通模式-调用qwen-vl对用户输入文本进行Grounding DINO检测提示词转换：'{user_description}' -> '{grounding_prompt}'"
                    )
                return grounding_prompt
            else:
                if self.logger:
                    self.logger.error(
                        f"普通模式-调用qwen-vl对用户输入文本进行Grounding DINO检测提示词转换失败: HTTP {response.status_code}"
                    )
                # 调用失败时使用兜底转换方法
                return self._fallback_convert(user_description)

        except Exception as e:
            if self.logger:
                self.logger.error(f"Qwen-VL格式转换异常: {str(e)}")
            # 直接返回最通用的故障检测类别
            return "defect."

    # 将qwen-vl返回的异常检测结果文本解析为结构化的字典数据
    def _parse_detection_result(self, content: str) -> Dict[str, Any]:
        """解析 Qwen-VL 返回的异常检测结果文本

        将模型返回的JSON格式文本解析为结构化的字典数据。
        模型输出格式（严格JSON）：
            {
                "is_abnormal": true/false,
                "confidence": 0-1之间的小数,
                "bboxes": [[x1,y1,x2,y2], ...],
                "description": "异常描述文本"
            }

        Args:
            content: Qwen-VL 返回的原始文本内容

        Returns:
            解析后的结构化结果字典，包含：
                - success: 是否成功解析
                - is_abnormal: 是否检测到异常
                - confidence: 置信度
                - bboxes: 边界框列表（归一化1000x1000坐标系）
                - description: 描述文本
        """
        result = {
            "success": True,
            "is_abnormal": False,
            "confidence": 1.0,
            "bboxes": [],
            "description": "",
        }

        try:
            content = content.strip()

            json_match = re.search(r"\{[\s\S]*\}", content)
            if json_match:
                content = json_match.group(0)

            parsed = json.loads(content)

            if isinstance(parsed, dict):
                if "is_abnormal" in parsed:
                    result["is_abnormal"] = bool(parsed["is_abnormal"])
                if "confidence" in parsed:
                    try:
                        result["confidence"] = float(parsed["confidence"])
                    except (ValueError, TypeError):
                        pass
                if "bboxes" in parsed:
                    try:
                        bboxes = parsed["bboxes"]
                        if isinstance(bboxes, list):
                            valid_bboxes = []
                            for bbox in bboxes:
                                if isinstance(bbox, list) and len(bbox) == 4:
                                    valid_bboxes.append([float(x) for x in bbox])
                            result["bboxes"] = valid_bboxes
                    except (ValueError, TypeError):
                        pass
                if "description" in parsed:
                    result["description"] = str(parsed["description"])

            if not result["description"]:
                result["description"] = content

        except json.JSONDecodeError:
            if self.logger:
                self.logger.warning(
                    f"普通模式-Qwen-VL故障检测：返回内容不是有效JSON格式，尝试旧格式解析: {content[:200]}"
                )
            self._parse_old_format(content, result)
        except Exception as e:
            if self.logger:
                self.logger.error(f"普通模式-Qwen-VL故障检测：解析检测结果失败: {e}")
            result["description"] = content

        return result

    def _parse_old_format(self, content: str, result: Dict[str, Any]) -> None:
        """旧格式解析（向后兼容）

        将模型返回的自然语言文本解析为结构化的字典数据。
        模型输出格式：
            结论：正常/异常
            置信度：0-1之间的小数
            坐标框：[x1,y1,x2,y2] （可选）
            描述：异常描述文本

        Args:
            content: Qwen-VL 返回的原始文本内容
            result: 结果字典，用于存储解析结果
        """
        try:
            lines = content.split("\n")
            for line in lines:
                if "结论" in line:
                    if "异常" in line:
                        result["is_abnormal"] = True
                    elif "正常" in line:
                        result["is_abnormal"] = False
                elif "置信度" in line:
                    try:
                        result["confidence"] = float(line.split(":")[-1].strip())
                    except ValueError:
                        pass
                elif "坐标框" in line:
                    try:
                        bbox_str = line.split("：", 1)[-1].strip()
                        bbox_str = bbox_str.replace("[", "").replace("]", "")
                        coords = [float(x.strip()) for x in bbox_str.split(",")]
                        if len(coords) == 4:
                            result["bboxes"] = [coords]
                    except (ValueError, IndexError):
                        pass
                elif "描述" in line:
                    result["description"] = line.split("：", 1)[-1].strip()

            if not result["description"]:
                result["description"] = content
        except Exception:
            result["description"] = content
