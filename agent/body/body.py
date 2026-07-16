#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero智能体主体

负责整体智能体流程的控制、流转、容错等：
- 流程控制：协调大脑、记忆、工具、技能的协作
- 容错机制：超时控制、降级策略、异常处理
- 对话存档：记录对话到json文件，文件名=对话标题名
"""

import os
import json
import uuid
import time
import re
from datetime import datetime
from typing import List, Dict, Any, Optional
from ..brain import ZeroBrain
from ..memory import MemoryManager


class ZeroBody:
    """Zero智能体主体"""

    def __init__(self, config, logger=None):
        # 系统配置对象
        self.config = config
        # 系统日志记录器
        self.logger = logger
        # 对话字典，键为对话标题，值为对话对象
        self.conversations = {}
        # 初始化对话存档目录
        self._init_conversation_dir()
        # 组装智能体大脑
        # 传递self作为body引用
        # 双向互动 ，大脑可以调用身体，身体也可以调用大脑
        self.brain = ZeroBrain(config, logger, self)
        # 组装智能体记忆管理器
        self.memory_manager = self.brain.get_memory_manager()

    # 初始化对话存档目录
    def _init_conversation_dir(self):
        """初始化对话存档目录"""
        # 默认对话存档目录为系统根目录下的"memory"子目录
        self.conversation_dir = getattr(self.config, "AGENT_MEMORY_DIR", "")
        if not self.conversation_dir:
            self.conversation_dir = os.path.join(self.config.BASE_DIR, "memory")
        os.makedirs(self.conversation_dir, exist_ok=True)
        # 初始化对话存档目录下的"trash"子目录，用于存储已删除的对话
        self.trash_dir = os.path.join(self.conversation_dir, "trash")
        os.makedirs(self.trash_dir, exist_ok=True)

    ########################################################
    # 对话管理
    ########################################################
    # 获取安全的对话标题名称，移除非法字符
    def _get_safe_title(self, title: str) -> str:
        """获取安全的对话标题名称，移除非法字符"""
        safe_title = re.sub(r'[\\/:*?"<>|]', "_", title)
        safe_title = safe_title.strip()
        return safe_title or "未命名对话"

    # 对话标题转换为存储对话的文件名
    def _title_to_filename(self, title: str) -> str:
        """对话标题转换为存储对话的文件名"""
        return f"{self._get_safe_title(title)}.json"

    # 文件名转换为对话标题
    def _filename_to_title(self, filename: str) -> str:
        """文件名转换为对话标题"""
        if filename.endswith(".json"):
            return filename[:-5]
        return filename

    # 获取对话标题名对应的对话记录存储路径
    def _get_filepath(self, title: str) -> str:
        """获取对话文件路径"""
        return os.path.join(self.conversation_dir, self._title_to_filename(title))

    # 从文件加载对话记录
    def _load_conversation(self, filepath: str) -> Optional[Dict[str, Any]]:
        """从文件加载对话"""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data
        except Exception as e:
            if self.logger:
                self.logger.error(f"加载对话记录存储文件失败 {filepath}: {e}")
            return None

    # 从对话历史初始化短期记忆
    def _init_short_term_memory_from_history(self, conversation: Dict[str, Any]):
        """从对话历史初始化短期记忆

        根据配置的轮数，从对话历史中提取最近的对话记录，初始化短期记忆。
        """
        messages = conversation.get("messages", [])
        if not messages:
            return

        max_rounds = getattr(self.config, "AGENT_SHORT_TERM_MEMORY_ROUNDS", 6)

        user_messages = []
        ai_messages = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                user_messages.append(content)
            elif role == "assistant":
                ai_messages.append(content)

        pair_count = min(len(user_messages), len(ai_messages))
        start_idx = max(0, pair_count - max_rounds)

        for i in range(start_idx, pair_count):
            user_msg = user_messages[i]
            ai_msg = ai_messages[i]
            self.memory_manager.short_term.add_memory(
                user_msg, ai_msg, check_compress=False
            )

    # 保存对话记录
    def _save_conversation(self, session_id: str):
        """保存对话记录"""
        conversation = self.conversations.get(session_id)
        if not conversation:
            return

        title = conversation.get("title", "无法获取对话标题名")
        filepath = self._get_filepath(title)

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(conversation, f, ensure_ascii=False, indent=2)

            if self.logger:
                self.logger.info(f"对话记录已保存: {filepath}")

        except Exception as e:
            if self.logger:
                self.logger.error(f"保存对话记录: {filepath} 失败: {e}")

    # 检查对话标题名称是否已存在
    def title_exists(self, title: str) -> bool:
        """检查标题是否已存在"""
        return os.path.exists(self._get_filepath(title))

    # 创建新对话
    def create_conversation(self, title: str = None) -> Dict[str, Any]:
        """创建新对话

        Args:
            title: 对话标题，不传则自动生成"新对话_时间戳"

        Returns:
            对话信息
        """
        # 用户未指定对话标题名，则自动生成"新对话_时间戳"标题名
        if title is None:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            title = f"新对话_{timestamp}"

        safe_title = self._get_safe_title(title)

        if self.title_exists(safe_title):
            return {"success": False, "error": f"标题 '{safe_title}' 已存在"}
        # 生成对话会话ID
        session_id = str(uuid.uuid4())
        # 生成对话记录存储路径
        filepath = self._get_filepath(safe_title)
        # 初始化对话对象
        conversation = {
            "id": session_id,
            "title": safe_title,
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "messages": [],
            "token_count": 0,
            "tool_calls": [],
            "system_prompt": self.brain.reasoning_engine.system_prompt,
            "model_params": {
                **getattr(self.config, "AGENT_MODEL_PARAMS", {}),
                "max_context_length": getattr(self.config, "AGENT_MAX_MODEL_LEN", 8192),
            },
            "user_feedback": {},
        }

        self.conversations[session_id] = conversation

        self.memory_manager.reset_short_term()

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(conversation, f, ensure_ascii=False, indent=2)

            if self.logger:
                self.logger.info(f"新对话{safe_title}已创建后端存储: {filepath}")

            return {
                "success": True,
                "id": session_id,
                "title": safe_title,
                "start_time": conversation["start_time"],
            }
        except Exception as e:
            if self.logger:
                self.logger.error(f"创建对话失败: {e}")
            del self.conversations[session_id]
            return {"success": False, "error": str(e)}

    # 打开指定对话标题名的对话，并初始化短期记忆
    def open_conversation(self, title: str) -> Optional[Dict[str, Any]]:
        """打开指定标题的对话，并初始化短期记忆"""
        filepath = self._get_filepath(title)
        if not os.path.exists(filepath):
            return None

        data = self._load_conversation(filepath)
        if data:
            session_id = data["id"]
            self.conversations[session_id] = data
            # 重置并初始化短期记忆
            self.memory_manager.reset_short_term()
            self._init_short_term_memory_from_history(data)

            return data
        return None

    # 更新对话标题名
    def update_conversation_title(
        self, session_id: str, new_title: str
    ) -> Dict[str, Any]:
        """更新会话标题

        Args:
            session_id: 会话ID
            new_title: 新标题

        Returns:
            操作结果
        """
        if session_id not in self.conversations:
            return {"success": False, "error": "会话不存在"}

        safe_new_title = self._get_safe_title(new_title)
        old_title = self.conversations[session_id].get("title", "")

        if safe_new_title == old_title:
            return {"success": True, "message": "标题未变化"}

        if self.title_exists(safe_new_title):
            return {"success": False, "error": f"标题 '{safe_new_title}' 已存在"}

        old_filepath = self._get_filepath(old_title)
        new_filepath = self._get_filepath(safe_new_title)

        try:
            self.conversations[session_id]["title"] = safe_new_title

            if os.path.exists(old_filepath):
                os.rename(old_filepath, new_filepath)

            self._save_conversation(session_id)

            if self.logger:
                self.logger.info(f"对话标题已更新: {old_title} -> {safe_new_title}")

            return {"success": True, "title": safe_new_title}

        except Exception as e:
            if self.logger:
                self.logger.error(f"更新会话标题失败: {e}")
            return {"success": False, "error": str(e)}

    # 删除指定对话
    def delete_conversation(self, session_id: str) -> Dict[str, Any]:
        """删除对话（移动到trash文件夹）

        Args:
            session_id: 会话ID

        Returns:
            操作结果
        """
        if session_id not in self.conversations:
            return {"success": False, "error": "会话不存在"}

        title = self.conversations[session_id].get("title", "")
        filepath = self._get_filepath(title)

        if not os.path.exists(filepath):
            return {"success": False, "error": "对话文件不存在"}

        try:
            trash_filename = self._title_to_filename(title)
            trash_filepath = os.path.join(self.trash_dir, trash_filename)

            counter = 1
            while os.path.exists(trash_filepath):
                name_parts = trash_filename.rsplit(".", 1)
                if len(name_parts) == 2:
                    trash_filename = f"{name_parts[0]}_{counter}.{name_parts[1]}"
                else:
                    trash_filename = f"{trash_filename}_{counter}"
                trash_filepath = os.path.join(self.trash_dir, trash_filename)
                counter += 1

            os.rename(filepath, trash_filepath)

            del self.conversations[session_id]

            if self.logger:
                self.logger.info(f"对话: {title} 已成功移动到trash: {trash_filepath}")

            return {"success": True, "message": "对话已删除"}

        except Exception as e:
            if self.logger:
                self.logger.error(f"删除对话: {title} 失败: {e}")
            return {"success": False, "error": str(e)}

    # 根据关键词搜索对话
    def get_conversations(self, keyword: str = None) -> List[Dict[str, Any]]:
        """获取会话列表（支持关键词搜索）

        Args:
            keyword: 搜索关键词（可选）

        Returns:
            对话列表
        """
        result = []

        files = [
            f
            for f in os.listdir(self.conversation_dir)
            if f.endswith(".json") and not f.startswith(".") and f != "memory.db"
        ]

        for filename in files:
            filepath = os.path.join(self.conversation_dir, filename)
            data = self._load_conversation(filepath)
            if not data:
                continue

            title = data.get("title", self._filename_to_title(filename))
            session_id = data.get("id", "")
            messages = data.get("messages", [])

            if keyword:
                keyword_lower = keyword.lower()
                title_matches = keyword_lower in title.lower()

                content_matches = False
                for msg in messages:
                    msg_content = msg.get("content", "")
                    if keyword_lower in msg_content.lower():
                        content_matches = True
                        break

                if not title_matches and not content_matches:
                    continue

            result.append(
                {
                    "id": session_id,
                    "title": title,
                    "start_time": data.get("start_time"),
                    "message_count": len(messages),
                }
            )

        result.sort(key=lambda x: x.get("start_time", ""), reverse=True)
        return result

    # 获取指定对话的历史记录
    def get_conversation_history(
        self, session_id: str, limit: int = 3, offset: int = 0
    ) -> Optional[Dict[str, Any]]:
        """获取会话历史记录（支持分页）

        Args:
            session_id: 会话ID
            limit: 返回消息数量限制，默认3条
            offset: 偏移量（从最新消息往前数），默认0

        Returns:
            对话历史
        """
        messages = []
        title = "未命名对话"
        start_time = None
        total_messages = 0

        if session_id in self.conversations:
            conv = self.conversations[session_id]
            messages = conv.get("messages", [])
            title = conv.get("title", "未命名对话")
            start_time = conv.get("start_time")
            total_messages = len(messages)
        else:
            for filename in os.listdir(self.conversation_dir):
                if (
                    not filename.endswith(".json")
                    or filename.startswith(".")
                    or filename == "memory.db"
                ):
                    continue

                filepath = os.path.join(self.conversation_dir, filename)
                data = self._load_conversation(filepath)
                if data and data.get("id") == session_id:
                    messages = data.get("messages", [])
                    title = data.get("title", self._filename_to_title(filename))
                    start_time = data.get("start_time")
                    total_messages = len(messages)
                    break

        if limit > 0:
            end_idx = len(messages) - offset
            start_idx = max(0, end_idx - limit)
            messages = messages[start_idx:end_idx]

        return {
            "id": session_id,
            "title": title,
            "messages": messages,
            "start_time": start_time,
            "total_messages": total_messages,
        }

    # 获取指定对话的完整历史记录
    def get_full_conversation_history(
        self, session_id: str
    ) -> Optional[Dict[str, Any]]:
        """获取完整会话历史"""
        return self.get_conversation_history(session_id, limit=-1)

    # 记录上次退出时的会话
    def record_last_conversation(self, session_id: str):
        """记录上次退出时的会话"""
        last_session_file = os.path.join(self.conversation_dir, ".last_session")
        try:
            with open(last_session_file, "w", encoding="utf-8") as f:
                json.dump(
                    {"session_id": session_id, "timestamp": datetime.now().isoformat()},
                    f,
                )
        except Exception as e:
            if self.logger:
                self.logger.error(f"记录上次会话失败: {e}")

    # 获取上次退出时的会话ID
    def get_last_conversation(self) -> Optional[str]:
        """获取上次退出时的会话ID"""
        last_session_file = os.path.join(self.conversation_dir, ".last_session")
        try:
            if os.path.exists(last_session_file):
                with open(last_session_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("session_id")
        except Exception as e:
            if self.logger:
                self.logger.error(f"读取上次会话失败: {e}")
        return None

    # 记录用户反馈（点赞/踩）
    def record_feedback(self, session_id: str, msg_id: str, feedback: str):
        """记录用户反馈（点赞/踩）

        Args:
            session_id: 会话ID
            msg_id: 消息ID
            feedback: 反馈类型（'accurate'表示点赞，'inaccurate'表示踩）
        """
        if session_id not in self.conversations:
            if self.logger:
                self.logger.error(f"会话不存在: {session_id}")
            return

        conversation = self.conversations[session_id]
        if "user_feedback" not in conversation:
            conversation["user_feedback"] = {}

        conversation["user_feedback"][msg_id] = {
            "feedback": feedback,
            "timestamp": datetime.now().isoformat(),
        }

        self._save_conversation(session_id)

        if self.logger:
            self.logger.info(
                f"用户反馈已记录: session_id={session_id}, msg_id={msg_id}, feedback={feedback}"
            )

    # 结束会话
    def end_session(self, session_id: str):
        """结束会话

        Args:
            session_id: 会话ID
        """
        if session_id not in self.conversations:
            if self.logger:
                self.logger.error(f"会话不存在: {session_id}")
            return

        conversation = self.conversations[session_id]
        conversation["end_time"] = datetime.now().isoformat()

        self._save_conversation(session_id)

        if self.logger:
            self.logger.info(
                f"会话已结束: session_id={session_id}, title={conversation.get('title')}"
            )

    ########################################################
    # 记忆管理
    ########################################################
    # 获取记忆管理器
    def get_memory_manager(self) -> MemoryManager:
        """获取记忆管理器"""
        return self.memory_manager

    # 压缩短期记忆
    def compress_memory(self, force: bool = True) -> Dict[str, Any]:
        """压缩短期记忆

        Args:
            force: 是否强制压缩（手动压缩时设为True，不检查阈值限制）

        Returns:
            压缩结果
        """
        if self.logger:
            self.logger.info(f"===== 开始压缩短期记忆 =====")
            self.logger.info(f"压缩模式: {'手动强制压缩' if force else '自动压缩'}")
        result = self.memory_manager.compress_short_term_memory(force=force)
        if self.logger:
            if result.get("success"):
                self.logger.info(f"短期记忆压缩成功: {result}")
            else:
                self.logger.info(
                    f"短期记忆压缩未执行: {result.get('reason', '未知原因')}"
                )
        return result

    ########################################################
    # tokens管理
    ########################################################
    # 获取token使用情况
    def get_token_usage(self) -> Dict[str, int]:
        """获取token使用情况"""
        return self.memory_manager.get_token_usage()

    # 获取模型最大上下文窗口大小
    def get_max_context_length(self) -> int:
        """获取模型最大上下文窗口大小"""
        try:
            qwen_manager = self.brain.get_qwen_manager()
            return qwen_manager.get_max_context_length()
        except Exception as e:
            if self.logger:
                self.logger.error(f"获取模型最大上下文窗口失败: {e}")
            return getattr(self.config, "AGENT_MAX_MODEL_LEN", 8192)

    ########################################################
    # 智能体大脑 处理用户消息
    ########################################################
    # 非流式处理
    def process_message(
        self,
        session_id: str,
        user_message: str,
        positive_files: List[str] = None,
        detect_files: List[str] = None,
    ) -> Dict[str, Any]:
        """处理用户消息

        Args:
            session_id: 会话ID
            user_message: 用户消息
            positive_files: 用户上传的正样本文件列表
            detect_files: 用户上传的待检测文件列表

        Returns:
            处理结果
        """
        if session_id not in self.conversations:
            if self.logger:
                self.logger.error(f"会话不存在: {session_id}")
            return {"success": False, "error": "会话不存在"}

        try:
            positive_files = positive_files or []
            detect_files = detect_files or []

            if self.logger:
                self.logger.info(f"===== 开始非流式处理用户消息 =====")
                self.logger.info(f"会话ID: {session_id}")
                self.logger.info(
                    f"用户消息: {user_message[:100]}..."
                    if len(user_message) > 100
                    else f"用户消息: {user_message}"
                )
                self.logger.info(f"正样本文件数量: {len(positive_files)}")
                self.logger.info(f"待检测文件数量: {len(detect_files)}")
                if positive_files:
                    self.logger.info(f"正样本文件列表: {positive_files}")
                if detect_files:
                    self.logger.info(f"待检测文件列表: {detect_files}")

            # 获取历史对话记录
            max_history_rounds = getattr(self.config, "AGENT_HISTORY_ROUNDS", 5)
            history = self.conversations[session_id]["messages"][
                -max_history_rounds * 2 :
            ]
            if self.logger:
                self.logger.info(f"使用历史对话轮数: {max_history_rounds}")
                self.logger.info(f"历史消息数: {len(history)}")

            # 思考并生成响应（非流式）
            think_result = self.brain.think(
                user_message, positive_files, detect_files, session_id, history
            )

            if self.logger:
                if think_result.get("success"):
                    self.logger.info(
                        f"响应长度: {len(think_result.get('response', ''))}"
                    )
                    self.logger.info(f"动作类型: {think_result.get('action', 'chat')}")
                else:
                    self.logger.error(f"思考失败: {think_result.get('error', '')}")

            # 正常消息返回的后处理
            if think_result.get("success"):
                # 记录用户消息和助手响应
                response = think_result.get("response", "")
                all_files = positive_files + detect_files

                # 提取工具调用信息
                tool_calls = []
                tool_call_matches = re.findall(
                    r"<tool_call>\s*(\{.*?\})\s*</tool_call>", response, re.DOTALL
                )
                for tc_match in tool_call_matches:
                    try:
                        tool_call_json = json.loads(tc_match)
                        tool_calls.append(
                            {
                                "name": tool_call_json.get("name", ""),
                                "arguments": tool_call_json.get("arguments", {}),
                            }
                        )
                    except Exception as e:
                        if self.logger:
                            self.logger.error(f"解析工具调用信息失败: {e}")

                # 清理响应内容中的工具调用标签
                clean_response = re.sub(
                    r"<tool_call>[\s\S]*?</tool_call>", "", response
                ).strip()

                user_msg_entry = {
                    "role": "user",
                    "content": user_message,
                    "files": all_files,
                    "positive_files": positive_files,
                    "detect_files": detect_files,
                    "timestamp": datetime.now().isoformat(),
                }
                self.conversations[session_id]["messages"].append(user_msg_entry)

                assistant_msg_entry = {
                    "role": "assistant",
                    "content": clean_response if clean_response else response,
                    "action": think_result.get("action", "chat"),
                    "timestamp": datetime.now().isoformat(),
                }
                if tool_calls:
                    assistant_msg_entry["tool_calls"] = tool_calls

                self.conversations[session_id]["messages"].append(assistant_msg_entry)
                if self.logger:
                    self.logger.info(f"消息已添加到对话历史")
                    self.logger.info(
                        f"当前对话消息总数: {len(self.conversations[session_id]['messages'])}"
                    )

                # 记录短期记忆
                self.memory_manager.add_short_term_memory(
                    user_message, response, all_files
                )
                if self.logger:
                    self.logger.info(f"消息已添加到短期记忆")

                # 保存对话记录
                self._save_conversation(session_id)

                token_usage = self.memory_manager.get_token_usage()
                should_compress = self.memory_manager.should_compress()
                if self.logger:
                    self.logger.info(f"Token使用情况: {token_usage}")
                    self.logger.info(f"是否需要压缩记忆: {should_compress}")

                return {
                    "success": True,
                    "response": response,
                    "action": think_result.get("action"),
                    "data": think_result.get("data"),
                    "token_usage": token_usage,
                    "should_compress": should_compress,
                }

            return think_result

        except Exception as e:
            if self.logger:
                self.logger.error(f"处理用户消息失败: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
                "response": getattr(
                    self.config,
                    "AGENT_EMPTY_RESPONSE",
                    "呃，Zero走神了@_@，请重新对我说。",
                ),
            }

    # 流式处理
    def process_message_stream(
        self,
        session_id: str,
        user_message: str,
        positive_files: List[str] = None,
        detect_files: List[str] = None,
    ):
        """处理用户消息（流式）

        Args:
            session_id: 会话ID
            user_message: 用户消息
            positive_files: 用户上传的正样本文件列表
            detect_files: 用户上传的待检测文件列表

        Yields:
            流式输出的内容
        """
        if session_id not in self.conversations:
            if self.logger:
                self.logger.error(f"会话不存在: {session_id}")
            yield "[ERROR]会话不存在[/ERROR]"
            return

        try:
            positive_files = positive_files or []
            detect_files = detect_files or []

            if self.logger:
                self.logger.info("===== 开始流式处理用户消息 =====")
                self.logger.info(f"会话ID: {session_id}")
                self.logger.info(f"用户消息: {user_message}")
                self.logger.info(f"正样本文件数量: {len(positive_files)}")
                self.logger.info(f"待检测文件数量: {len(detect_files)}")

            # 获取历史对话记录
            max_history_rounds = getattr(self.config, "AGENT_HISTORY_ROUNDS", 5)
            history = self.conversations[session_id]["messages"][
                -max_history_rounds * 2 :
            ]
            if self.logger:
                self.logger.info(f"使用历史对话轮数: {max_history_rounds}")
                self.logger.info(f"传递给智能体的历史消息数: {len(history)}")

            # 思考并生成响应（流式）
            full_response = ""
            chunk_count = 0
            tool_calls = []

            for chunk in self.brain.think_stream(
                user_message, positive_files, detect_files, session_id, history
            ):
                chunk_count += 1
                yield chunk

                # 产生了最终回复
                if not chunk.startswith("["):
                    full_response += chunk
                else:
                    if self.logger:
                        self.logger.info(f"流式输出: {chunk}...")
                    # 提取工具调用信息
                    tool_call_match = re.search(
                        r"\[TOOL_CALL\]([\s\S]*?)\[/TOOL_CALL\]", chunk
                    )
                    if tool_call_match:
                        try:
                            tool_call_data = json.loads(tool_call_match.group(1))
                            if isinstance(tool_call_data, list):
                                tool_calls.extend(tool_call_data)
                            elif isinstance(tool_call_data, dict):
                                tool_calls.append(tool_call_data)
                        except Exception as e:
                            if self.logger:
                                self.logger.error(f"解析工具调用信息失败: {e}")
            if self.logger:
                self.logger.info("流式响应结束")
                self.logger.info(f"完整响应长度: {len(full_response)}")
                self.logger.info(f"工具调用数量: {len(tool_calls)}")

            # 清理响应内容中的工具调用标签，确保content只包含最终回复
            clean_response = re.sub(
                r"<tool_call>[\s\S]*?</tool_call>", "", full_response
            ).strip()
            if not clean_response:
                if self.logger:
                    self.logger.error("响应为空，使用默认提示语")
                clean_response = getattr(
                    self.config,
                    "AGENT_EMPTY_RESPONSE",
                    "呃，Zero走神了@_@，请重新对我说。",
                )

            # 记录用户消息和智能体回复到对话记录文件中
            all_files = positive_files + detect_files
            self.conversations[session_id]["messages"].append(
                {
                    "role": "user",
                    "content": user_message,
                    "files": all_files,
                    "positive_files": positive_files,
                    "detect_files": detect_files,
                    "timestamp": datetime.now().isoformat(),
                }
            )
            assistant_msg = {
                "role": "assistant",
                "content": clean_response,
                "action": "chat",
                "timestamp": datetime.now().isoformat(),
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            self.conversations[session_id]["messages"].append(assistant_msg)
            if self.logger:
                self.logger.info("智能体对话消息已添加到对话历史")
                self.logger.info(
                    f"当前对话消息总数: {len(self.conversations[session_id]['messages'])}"
                )

            # 更新短期记忆
            self.memory_manager.add_short_term_memory(
                user_message, clean_response, all_files
            )
            if self.logger:
                self.logger.info("智能体对话消息已更新到短期记忆")

            # 保存对话记录
            self._save_conversation(session_id)

            if self.logger:
                self.logger.info("===== 流式处理完成 =====")

        except Exception as e:
            if self.logger:
                self.logger.error("智能体流式处理消息失败: {e}", exc_info=True)
            yield f"[ERROR]{str(e)}[/ERROR]"
