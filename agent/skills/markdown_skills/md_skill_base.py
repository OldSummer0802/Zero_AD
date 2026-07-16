#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Markdown 提示词式技能基类
解析 skill.md 文件，内部执行迷你 ReAct 循环，由大模型主导流程
"""
import os
import re
import json
import requests
from typing import Dict, Any, List
from ..base_skill import BaseSkill


class MdSkillBase(BaseSkill):
    md_file_path: str = ""

    def __init__(self, config=None, logger=None, tool_executor=None, body=None, openai_tools=None):
        super().__init__(config, logger, tool_executor, body)
        self.openai_tools = openai_tools or []
        self._parse_md_file()
        self.max_inner_steps = 3

    def _parse_md_file(self):
        if not os.path.exists(self.md_file_path):
            raise FileNotFoundError(f"技能MD文件不存在: {self.md_file_path}")

        with open(self.md_file_path, "r", encoding="utf-8") as f:
            md_content = f.read()

        self.skill_name = self._extract_md_field(md_content, "技能ID") or os.path.basename(os.path.dirname(self.md_file_path))
        self.skill_display_name = self._extract_md_field(md_content, "技能名称") or self.skill_name
        self.skill_description = self._extract_md_field(md_content, "技能描述") or ""
        keywords_str = self._extract_md_field(md_content, "触发关键词")
        self.skill_keywords = [k.strip() for k in keywords_str.split(",")] if keywords_str else []
        tools_str = self._extract_md_field(md_content, "依赖工具")
        self.required_tools = [t.strip() for t in tools_str.split(",")] if tools_str else []

        self.skill_instruction = md_content

        self.skill_params = {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {
                    "type": "string",
                    "description": "用户的具体需求描述"
                },
                "context": {
                    "type": "string",
                    "description": "额外上下文信息"
                }
            }
        }

    def _extract_md_field(self, md_text: str, field_name: str) -> str:
        pattern = rf"##\s*{field_name}[：:]\s*(.*?)(?=\n##|\Z)"
        match = re.search(pattern, md_text, re.DOTALL)
        return match.group(1).strip() if match else ""

    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        user_query = params.get("query", "")
        extra_context = params.get("context", "")

        messages = [
            {"role": "system", "content": self._build_inner_system_prompt()},
            {"role": "user", "content": f"用户需求：{user_query}\n\n额外上下文：{extra_context}"}
        ]

        final_result = ""
        for step in range(self.max_inner_steps):
            self._log(f"内部 ReAct 第 {step+1} 步")
            resp = self._call_inner_model(messages)
            finish_reason = resp.get("finish_reason")
            content = resp.get("content", "")

            if finish_reason == "stop":
                final_result = content
                break

            if finish_reason == "tool_calls":
                tool_calls = resp.get("tool_calls", [])
                messages.append(resp.get("message"))
                for tc in tool_calls:
                    tool_name = tc["name"]
                    tool_args = tc["arguments"]
                    if tool_name not in self.required_tools:
                        observation = json.dumps({
                            "success": False,
                            "message": f"不允许调用工具 {tool_name}，仅可使用：{','.join(self.required_tools)}"
                        }, ensure_ascii=False)
                    else:
                        tool_result = self.tool_executor.run_tool(tool_name, tool_args)
                        observation = json.dumps(tool_result, ensure_ascii=False)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": observation
                    })
                continue

        if not final_result:
            messages.append({"role": "user", "content": "请基于以上信息直接输出最终结果"})
            resp = self._call_inner_model(messages)
            final_result = resp.get("content", "")

        return {
            "result": final_result,
            "inner_steps": step + 1,
            "skill_instruction_used": self.skill_name
        }

    def _build_inner_system_prompt(self) -> str:
        base_rule = """
你需要严格遵循上方的技能规则完成任务，可以调用指定的工具。
需要调用工具时，使用标准的 function call 格式输出。
信息充足后直接输出最终结果，不要额外解释。
        """
        return self.skill_instruction + "\n\n" + base_rule

    def _call_inner_model(self, messages: List[Dict]) -> Dict:
        base_url = f"http://{self.config.QWEN_VL_HOST}:{self.config.QWEN_VL_PORT}/v1"
        available_tools = self._get_available_tools()
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                json={
                    "model": "qwen3-vl",
                    "messages": messages,
                    "tools": available_tools,
                    "tool_choice": "auto",
                    "temperature": 0.3,
                    "max_tokens": 1024
                },
                timeout=120
            )
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            message = choice["message"]
            result = {
                "finish_reason": choice.get("finish_reason"),
                "content": message.get("content", ""),
                "message": message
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
                        "arguments": args
                    })
                result["tool_calls"] = tool_calls
                result["finish_reason"] = "tool_calls"
            return result
        except Exception as e:
            self._log(f"内部模型调用失败: {e}", level="error")
            return {
                "finish_reason": "stop",
                "content": f"执行失败：{str(e)}",
                "tool_calls": []
            }

    def _get_available_tools(self) -> List[Dict]:
        if not self.openai_tools:
            return []
        return [t for t in self.openai_tools if t["function"]["name"] in self.required_tools]