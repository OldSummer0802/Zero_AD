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

    def detect_abnormality(
        self, image_path: str, description: str = ""
    ) -> Dict[str, Any]:
        """调用 Qwen-VL 进行异常检测

        分析输入图片，判断是否存在异常情况，并返回异常检测结果。
        这是故障检测系统中二次判定的核心环节，用于对 Patchcore 和 Grounding DINO
        检测结果处于模糊区间的图片进行最终判定。

        请求格式（OpenAI 兼容）：
            messages 数组包含用户消息，content 是多模态内容数组：
            - type: "text" - 文本提示词
            - type: "image_url" - base64 编码的图片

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
                f"Qwen-VL检测：开始检测图片 {os.path.basename(image_path)}"
            )

        # 加载异常检测提示词模板，失败则使用内置默认模板
        template = self._load_prompt("qwen_vl_detect")
        if not template:
            template = """
你是一个专业的工业故障检测分析专家。请分析这张图片，判断是否存在以下异常情况：
{description}

请按照以下格式回答：
结论：正常/异常
置信度：0-1之间的小数
描述：简要描述检测结果
"""

        # 填充提示词模板
        full_prompt = template.format(
            description=description if description else "异常缺陷"
        )

        # 将图片编码为 base64 格式
        image_b64 = self.encode_image(image_path)

        # 构造 OpenAI 兼容格式的多模态消息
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
            # 发送 HTTP POST 请求到 Qwen-VL 服务
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": 1024,
                    "temperature": 0.1,  # 低温度，确保检测结果的一致性
                },
                timeout=self.timeout,
            )

            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                # 解析模型返回的文本结果为结构化数据
                parsed_result = self._parse_detection_result(content)
                if self.logger:
                    self.logger.info(
                        f"Qwen-VL检测：{os.path.basename(image_path)} - {'异常' if parsed_result.get('is_abnormal') else '正常'}"
                    )
                return parsed_result
            else:
                if self.logger:
                    self.logger.error(f"Qwen-VL检测失败: HTTP {response.status_code}")
                return {
                    "success": False,
                    "error": f"HTTP {response.status_code}: {response.text}",
                }

        except Exception as e:
            if self.logger:
                self.logger.error(f"Qwen-VL检测异常: {str(e)}")
            return {"success": False, "error": str(e)}

    def get_abnormal_description(self, image_path: str, bbox_str: str = "") -> str:
        """获取异常原因描述

        针对已判定为异常的图片，调用 Qwen-VL 生成详细的自然语言描述，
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
        if not template:
            template = """
你是一个专业的工业故障检测专家。这张图片已被判定为存在异常。

请基于以下信息简要描述异常情况：
- 检测到的异常区域坐标（假设图像大小为[1000,1000]）：{bboxes}

请用不超过50个汉字描述：
1. 异常类型（如裂纹、磨损、腐蚀等）
2. 异常位置

保持描述简洁专业。
"""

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
                    "max_tokens": 1024,
                    "temperature": 0.7,  # 中等温度，平衡创造性和准确性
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
        template = self._load_prompt(f"qwen_vl_{content_type}")
        if not template:
            # 使用内置的默认提示词
            templates = {
                "joke": "请讲一个简短有趣的笑话，不要太长。",
                "story": "请讲一个简短的历史典故或有趣的小故事，大约100-200字。",
                "idiom": "请介绍一个成语典故，包括成语含义、出处和相关故事，大约100-200字。",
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
        if not template:
            template = """请将用户描述的异常类型转换为Grounding DINO目标检测模型要求的格式。

Grounding DINO格式要求：
1. 必须是英文单词或短语，单词之间用空格分隔（不要用下划线）
2. 多个物体之间用". "（点加空格）分割
3. 最后以点结束
4. 只输出转换后的英文格式，不要其他内容

示例：
输入：裂纹、划痕、腐蚀
输出：crack. scratch. corrosion.

输入：塑料袋，异物，鸟类尸体
输出：plastic bag. foreign object. bird body.

输入：{description}

输出："""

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

                # 后处理：将下划线替换为空格（Grounding DINO 不支持下划线）
                grounding_prompt = grounding_prompt.replace("_", " ")

                # 后处理：确保以点结尾
                if not grounding_prompt.endswith("."):
                    grounding_prompt += "."

                if self.logger:
                    self.logger.info(
                        f"Qwen-VL格式转换：'{user_description}' -> '{grounding_prompt}'"
                    )
                return grounding_prompt
            else:
                if self.logger:
                    self.logger.error(
                        f"Qwen-VL格式转换失败: HTTP {response.status_code}"
                    )
                # 调用失败时使用兜底转换方法
                return self._fallback_convert(user_description)

        except Exception as e:
            if self.logger:
                self.logger.error(f"Qwen-VL格式转换异常: {str(e)}")
            # 调用异常时使用兜底转换方法
            return self._fallback_convert(user_description)

    def _fallback_convert(self, user_description: str) -> str:
        """Qwen-VL 不可用时的兜底转换方法

        使用预定义的中英文映射表进行简单的关键词匹配转换，
        确保在 Qwen-VL 服务不可用时系统仍能正常工作。

        Args:
            user_description: 用户输入的描述文本

        Returns:
            转换后的 Grounding DINO 格式提示词
        """
        # 常见工业缺陷的中英文映射表
        common_mapping = {
            "裂纹": "crack",
            "划痕": "scratch",
            "腐蚀": "corrosion",
            "生锈": "rust",
            "松动": "loose",
            "断裂": "break",
            "变形": "deformation",
            "污渍": "stain",
            "缺口": "chip",
            "凹陷": "dent",
            "凸起": "bulge",
            "磨损": "wear",
            "气泡": "bubble",
            "杂质": "impurity",
            "色差": "color difference",
            "错位": "misalignment",
            "缺失": "missing",
            "脱落": "detachment",
            "渗漏": "leakage",
            "烧焦": "burn",
        }

        result_parts = []
        desc_lower = user_description.lower()

        # 在用户描述中查找匹配的关键词
        for cn, en in common_mapping.items():
            if cn in desc_lower:
                result_parts.append(en)

        # 如果没有找到任何匹配，使用默认的 "defect"
        if not result_parts:
            result_parts = ["defect"]

        # 用 ". " 连接，符合 Grounding DINO 格式要求
        return ". ".join(result_parts)

    def _parse_detection_result(self, content: str) -> Dict[str, Any]:
        """解析 Qwen-VL 返回的异常检测结果文本

        将模型返回的自然语言文本解析为结构化的字典数据。
        模型输出格式：
            结论：正常/异常
            置信度：0-1之间的小数
            坐标框：[x1,y1,x2,y2] （可选）
            描述：异常描述文本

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
            "confidence": 0.0,
            "bboxes": [],
            "description": "",
        }

        try:
            lines = content.split("\n")
            for line in lines:
                # 解析"结论"行，判断是否异常
                if "结论" in line:
                    if "异常" in line:
                        result["is_abnormal"] = True
                    elif "正常" in line:
                        result["is_abnormal"] = False
                # 解析"置信度"行，提取浮点数值
                elif "置信度" in line:
                    try:
                        result["confidence"] = float(line.split(":")[-1].strip())
                    except ValueError:
                        pass
                # 解析"坐标框"行，提取边界框坐标
                elif "坐标框" in line:
                    try:
                        # 解析坐标框，格式如 [x1,y1,x2,y2]
                        bbox_str = line.split("：", 1)[-1].strip()
                        bbox_str = bbox_str.replace("[", "").replace("]", "")
                        coords = [float(x.strip()) for x in bbox_str.split(",")]
                        if len(coords) == 4:
                            result["bboxes"] = [coords]
                    except (ValueError, IndexError):
                        pass
                # 解析"描述"行，提取异常描述
                elif "描述" in line:
                    result["description"] = line.split("：", 1)[-1].strip()

            # 如果没有提取到描述，使用全部原始内容作为描述
            if not result["description"]:
                result["description"] = content

        except Exception:
            # 解析异常时，将全部内容作为描述
            result["description"] = content

        return result
