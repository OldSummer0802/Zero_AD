#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
搜索工具

支持多种搜索：
- 故障库搜索（description字段模糊匹配）
- 漏报库搜索（description字段模糊匹配）
- 误报库搜索（description字段模糊匹配）
- 历史对话记录搜索（根据对话标题名，返回markdown格式）
- 互联网搜索（使用搜索引擎，解析页面内容并调用Qwen-VL总结）
- 记忆搜索（短期记忆、长期记忆）
"""

import sqlite3
import json
import os
import re
import time
import random
from typing import List, Dict, Any, Optional

from bs4 import BeautifulSoup
import requests
from PyPDF2 import PdfReader


class SearchTool:
    """搜索工具"""

    def __init__(self, config, memory_manager=None, logger=None):
        self.config = config
        self.memory_manager = memory_manager
        self.logger = logger
        self.db_path = config.DATABASE_PATH
        self.content_cache = {}

    def _get_random_headers(self):
        """构建随机请求头池，模拟不同浏览器/设备"""
        user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:130.0) Gecko/20100101 Firefox/130.0",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36 Edg/128.0.0.0"
        ]

        headers_pool = [
            {
                'User-Agent': ua,
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
                'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6',
                'Accept-Encoding': 'gzip, deflate, br',
                'Referer': 'https://www.bing.com/',
                'Sec-Fetch-Dest': 'document',
                'Sec-Fetch-Mode': 'navigate',
                'Sec-Fetch-Site': 'cross-site',
                'Sec-Fetch-User': '?1',
                'Upgrade-Insecure-Requests': '1',
                'Connection': 'keep-alive',
                'Cache-Control': 'max-age=0'
            }
            for ua in user_agents
        ]

        return random.choice(headers_pool)

    def search_fault_library(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """搜索故障库（description字段模糊匹配）"""
        return self._search_table_by_description('fault_library', query, limit)

    def search_missed_library(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """搜索漏报库（description字段模糊匹配）"""
        return self._search_table_by_description('missed_report_library', query, limit)

    def search_false_alarm_library(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """搜索误报库（description字段模糊匹配）"""
        return self._search_table_by_description('false_alarm_library', query, limit)

    def _search_table_by_description(self, table_name: str, query: str, limit: int) -> List[Dict[str, Any]]:
        """根据description字段搜索表（模糊匹配：关键词 in description）"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute(f'''
                SELECT * FROM {table_name}
                WHERE description LIKE ?
                ORDER BY created_at DESC
                LIMIT ?
            ''', (f'%{query}%', limit))

            results = []
            for row in cursor.fetchall():
                results.append(dict(row))

            conn.close()
            return results
        except Exception as e:
            if self.logger:
                self.logger.error(f"搜索{table_name}失败: {e}")
            return []

    def search_all_libraries(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """搜索所有库，合并结果并区分来源"""
        results = []

        fault_results = self.search_fault_library(query, limit)
        for item in fault_results:
            item['source_library'] = 'fault_library'
            item['source_name'] = '故障库'
            results.append(item)

        missed_results = self.search_missed_library(query, limit)
        for item in missed_results:
            item['source_library'] = 'missed_report_library'
            item['source_name'] = '漏报库'
            results.append(item)

        false_results = self.search_false_alarm_library(query, limit)
        for item in false_results:
            item['source_library'] = 'false_alarm_library'
            item['source_name'] = '误报库'
            results.append(item)

        results.sort(key=lambda x: x.get('created_at', ''), reverse=True)

        return {
            'success': True,
            'query': query,
            'results': results,
            'total': len(results),
            'breakdown': {
                'fault_library': len(fault_results),
                'missed_report_library': len(missed_results),
                'false_alarm_library': len(false_results),
            }
        }

    def search_history(self, query: str, chat_title: str = None, limit: int = 5) -> Dict[str, Any]:
        """搜索历史对话记录，返回markdown格式"""
        results = []
        memory_dir = getattr(self.config, 'MEMORY_DIR', getattr(self.config, 'AGENT_MEMORY_DIR', None))

        if not os.path.exists(memory_dir):
            return {'success': True, 'query': query, 'results': [], 'total': 0}

        try:
            for filename in os.listdir(memory_dir):
                if not filename.endswith('.json'):
                    continue

                if chat_title and chat_title not in filename:
                    continue

                filepath = os.path.join(memory_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    title = data.get('title', filename)
                    messages = data.get('messages', [])

                    matched_parts = []
                    current_conversation = []

                    for msg in messages:
                        content = msg.get('content', '')
                        files = msg.get('files', [])

                        content_with_files = content
                        if files:
                            file_paths = []
                            for f in files:
                                if isinstance(f, dict):
                                    file_paths.append(f.get('path', f.get('url', '')))
                                else:
                                    file_paths.append(str(f))
                            content_with_files += "\n【附件文件】：" + ", ".join(file_paths)

                        msg_text = ""
                        if msg.get('role') == 'user':
                            msg_text = f"用户：{content_with_files}"
                        elif msg.get('role') == 'assistant':
                            msg_text = f"AI回复：{content_with_files}"
                        elif msg.get('role') == 'tool':
                            msg_text = f"工具结果：{content_with_files}"

                        if query in content or query in title:
                            if current_conversation:
                                matched_parts.append('\n'.join(current_conversation))
                                current_conversation = []
                            current_conversation.append(msg_text)
                        elif current_conversation:
                            current_conversation.append(msg_text)
                            if len(current_conversation) >= 4:
                                matched_parts.append('\n'.join(current_conversation))
                                current_conversation = []

                    if current_conversation:
                        matched_parts.append('\n'.join(current_conversation))

                    if matched_parts:
                        markdown_content = f"## 对话：{title}\n\n"
                        for i, part in enumerate(matched_parts[:limit]):
                            markdown_content += f"### 匹配片段 {i+1}\n\n{part}\n\n"

                        results.append({
                            'chat_title': title,
                            'file_name': filename,
                            'markdown_content': markdown_content,
                            'total_matched': len(matched_parts),
                        })

                except Exception as e:
                    if self.logger:
                        self.logger.warning(f"读取对话文件失败 {filename}: {e}")
                    continue

            results.sort(key=lambda x: x['total_matched'], reverse=True)

            return {
                'success': True,
                'query': query,
                'results': results[:limit],
                'total': len(results),
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"搜索历史对话失败: {e}")
            return {'success': False, 'message': str(e), 'query': query, 'results': []}

    def web_search(self, query: str, limit: int = 5, summarize: bool = True) -> Dict[str, Any]:
        """互联网搜索，使用必应中国版搜索，获取网页完整内容并调用Qwen-VL总结"""
        try:
            results = []
            skipped_count = 0

            search_url = f"https://cn.bing.com/search?q={requests.utils.quote(query)}"
            headers = self._get_random_headers()

            response = requests.get(search_url, headers=headers, timeout=15, allow_redirects=True)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'html.parser')

            all_items = soup.find_all('li', class_='b_algo')

            if self.logger:
                self.logger.info(f"搜索结果共 {len(all_items)} 条，目标获取 {limit} 条有效内容")

            for item in all_items:
                if len(results) >= limit:
                    break

                title_tag = item.find('h2')
                link_tag = item.find('a')
                snippet_tag = item.find('p', class_='b_lineclamp2') or item.find('p')

                if title_tag and link_tag:
                    title = title_tag.get_text(strip=True)
                    url = link_tag.get('href', '')
                    snippet = snippet_tag.get_text(strip=True) if snippet_tag else ''

                    if url.startswith('/'):
                        url = 'https://cn.bing.com' + url

                    full_content = self._fetch_page_content(url)

                    if full_content:
                        page_content = full_content
                        if summarize:
                            page_content = self._summarize_content(title, full_content)

                        results.append({
                            'title': title,
                            'url': url,
                            'content': page_content,
                            'source': url,
                            'snippet': snippet,
                            'content_type': 'full',
                        })

                        if self.logger:
                            self.logger.info(f"成功获取完整内容: {title}, 当前有效结果: {len(results)}/{limit}")
                    else:
                        page_content = snippet
                        if summarize and snippet:
                            page_content = self._summarize_content(title, snippet)

                        results.append({
                            'title': title,
                            'url': url,
                            'content': page_content,
                            'source': url,
                            'snippet': snippet,
                            'content_type': 'snippet',
                        })

                        if self.logger:
                            self.logger.info(f"使用搜索摘要: {title}, 当前有效结果: {len(results)}/{limit}")
                else:
                    skipped_count += 1

            if self.logger:
                self.logger.info(f"搜索完成，获取有效内容 {len(results)} 条，跳过 {skipped_count} 条")

            return {
                'success': True,
                'query': query,
                'results': results,
                'total': len(results),
                'summarized': summarize,
                'skipped': skipped_count,
            }

        except Exception as e:
            error_msg = str(e)
            if 'timeout' in error_msg.lower():
                error_msg = f'互联网搜索超时，请检查网络连接。错误: {error_msg}'
            elif 'connection' in error_msg.lower():
                error_msg = f'互联网连接失败，请检查网络设置。错误: {error_msg}'

            if self.logger:
                self.logger.error(f"互联网搜索失败: {e}")

            return {
                'success': False,
                'message': error_msg,
                'query': query,
                'results': [],
            }

    def _fetch_page_content(self, url: str) -> str:
        """获取网页完整内容，支持多级fallback机制"""
        if url in self.content_cache:
            if self.logger:
                self.logger.info(f"使用缓存内容 {url}")
            return self.content_cache[url]

        content = self._fetch_direct(url)
        if content:
            self.content_cache[url] = content
            if self.logger:
                self.logger.info(f"直接获取成功 {url}: {len(content)} chars")
            return content

        if self.logger:
            self.logger.warning(f"无法获取页面内容 {url}，使用搜索摘要")
        return ""

    def _fetch_direct(self, url: str) -> str:
        """直接使用requests获取页面内容，增强反爬保护，支持PDF解析"""
        try:
            max_retries = 2
            session = requests.Session()

            for attempt in range(max_retries):
                if attempt > 0:
                    time.sleep(random.uniform(1.0, 2.0))

                headers = self._get_random_headers()

                try:
                    response = session.get(
                        url,
                        headers=headers,
                        timeout=10,
                        allow_redirects=True,
                        verify=False
                    )

                    if response.status_code in [403, 429, 503]:
                        if self.logger:
                            self.logger.warning(f"直接获取被拒绝 {url}: HTTP {response.status_code}, 重试 {attempt+1}/{max_retries}")
                        session.cookies.clear()
                        continue

                    response.raise_for_status()

                    content_type = response.headers.get('content-type', '')

                    if 'application/pdf' in content_type or url.lower().endswith('.pdf'):
                        content = self._extract_pdf_content(response.content)
                        if content and len(content) > 300:
                            return content
                        return ""

                    soup = BeautifulSoup(response.text, 'html.parser')

                    for tag in soup(['script', 'style', 'nav', 'footer', 'aside', 'header', 'iframe', 'noscript']):
                        tag.decompose()

                    content = self._extract_main_content(soup)

                    lines = [line.strip() for line in content.split('\n') if line.strip()]
                    cleaned_content = '\n'.join(lines)

                    if len(cleaned_content) > 300:
                        return cleaned_content

                except requests.RequestException as e:
                    if self.logger:
                        self.logger.warning(f"直接获取失败 {url}: {e}, 重试 {attempt+1}/{max_retries}")
                    session.cookies.clear()
                    continue

            return ""

        except Exception as e:
            if self.logger:
                self.logger.warning(f"直接获取失败 {url}: {e}")
            return ""

    def _extract_pdf_content(self, pdf_bytes):
        """从PDF二进制内容中提取文本"""
        try:
            import io
            reader = PdfReader(io.BytesIO(pdf_bytes))
            text = ""
            for page in reader.pages[:10]:
                text += page.extract_text() + "\n"

            lines = [line.strip() for line in text.split('\n') if line.strip()]
            cleaned_text = '\n'.join(lines)

            return cleaned_text
        except Exception as e:
            if self.logger:
                self.logger.warning(f"PDF解析失败: {e}")
            return ""

    def _extract_main_content(self, soup):
        """智能提取页面主内容，支持多种页面结构"""
        content_selectors = [
            ('main', {}),
            ('article', {}),
            ('div', {'class': ['content', 'main-content', 'article-content', 'article', 'container', 'post-content', 'entry-content']}),
            ('div', {'id': ['content', 'main', 'article', 'post']}),
            ('section', {'class': ['content', 'main']}),
            ('div', {'class': ['blog-content', 'news-content', 'detail-content', 'page-content']}),
        ]

        for tag_name, attrs in content_selectors:
            if attrs:
                if 'class' in attrs:
                    for cls in attrs['class']:
                        element = soup.find(tag_name, class_=cls)
                        if element:
                            return element.get_text(separator='\n', strip=True)
                elif 'id' in attrs:
                    for id_val in attrs['id']:
                        element = soup.find(tag_name, id=id_val)
                        if element:
                            return element.get_text(separator='\n', strip=True)
            else:
                element = soup.find(tag_name)
                if element:
                    return element.get_text(separator='\n', strip=True)

        all_text = soup.get_text(separator='\n', strip=True)
        text_lines = all_text.split('\n')

        if len(text_lines) > 20:
            return all_text

        return all_text

    def _fetch_jina_reader(self, url: str) -> str:
        """使用Jina Reader API获取页面内容（绕过反爬）"""
        try:
            jina_url = f"https://r.jina.ai/{url}"
            headers = {
                'Accept': 'text/plain',
                'User-Agent': 'curl/8.6.0',
            }

            response = requests.get(jina_url, headers=headers, timeout=15)
            response.raise_for_status()

            content = response.text.strip()

            if len(content) > 500:
                lines = [line.strip() for line in content.split('\n') if line.strip()]
                cleaned_content = '\n'.join(lines)
                return cleaned_content

            if self.logger:
                self.logger.info(f"Jina Reader内容较短 ({len(content)} chars)")
            return ""

        except Exception as e:
            if self.logger:
                self.logger.warning(f"Jina Reader获取失败 {url}: {e}")
            return ""

    def _fetch_google_cache(self, url: str) -> str:
        """使用Google Cache获取页面内容"""
        try:
            cache_url = f"https://webcache.googleusercontent.com/search?q=cache:{requests.utils.quote(url)}"
            headers = self._get_random_headers()

            response = requests.get(cache_url, headers=headers, timeout=15, allow_redirects=True)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'html.parser')

            for script in soup(['script', 'style', 'nav', 'footer', 'aside', 'header']):
                script.decompose()

            main_content = soup.find('main') or soup.find('article') or soup.find('div', class_=['content', 'main-content', 'article-content', 'article', 'container'])

            if main_content:
                content = main_content.get_text(separator='\n', strip=True)
            else:
                content = soup.get_text(separator='\n', strip=True)

            lines = [line.strip() for line in content.split('\n') if line.strip()]
            cleaned_content = '\n'.join(lines)

            if len(cleaned_content) > 500:
                return cleaned_content

            return ""

        except Exception as e:
            if self.logger:
                self.logger.warning(f"Google Cache获取失败 {url}: {e}")
            return ""

    def _summarize_content(self, title: str, content: str) -> str:
        """调用Qwen-VL总结页面内容"""
        try:
            base_url = f"http://{self.config.QWEN_VL_HOST}:{self.config.QWEN_VL_PORT}/v1"

            prompt = f"""请对以下网页内容进行总结：

网页标题：{title}

网页内容：
{content[:3000]}

请用简洁的语言总结该网页的核心内容，包括主要观点、关键信息和结论。总结长度控制在200字以内。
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

            response.raise_for_status()
            result = response.json()

            if result.get('choices') and result['choices'][0].get('message'):
                return result['choices'][0]['message'].get('content', '')

            return content[:500]

        except Exception as e:
            if self.logger:
                self.logger.warning(f"调用Qwen-VL总结失败: {e}")
            return content[:500]

    def search_short_term(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """搜索短期记忆"""
        if not self.memory_manager or not self.memory_manager.short_term:
            return []
        return self.memory_manager.short_term.search(query, limit)

    def search_long_term(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """搜索长期记忆"""
        if not self.memory_manager or not self.memory_manager.long_term:
            return []
        return self.memory_manager.long_term.search(query, limit)

    def search_memory(self, query: str, limit: int = 5) -> Dict[str, List[Dict[str, Any]]]:
        """搜索所有记忆"""
        return {
            'short_term': self.search_short_term(query, limit),
            'long_term': self.search_long_term(query, limit)
        }

    def get_recent_memory(self, rounds: int = 3) -> List[Dict[str, Any]]:
        """获取最近几轮记忆"""
        if not self.memory_manager or not self.memory_manager.short_term:
            return []
        memories = self.memory_manager.short_term.get_memory()
        return memories[-rounds:] if len(memories) > rounds else memories
