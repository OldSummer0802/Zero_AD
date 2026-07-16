#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件操作工具

支持文件的读取、写入和搜索：
- 根据指定路径读取不同格式的文件（图片、视频、文本等）
- 将内容写入outputs文件夹（只允许写入当前项目的outputs文件夹）
- 根据关键词在指定路径的文件中搜索相关内容（类似grep）
"""

import os
import re
import base64
from typing import Dict, Any, List


class FileTool:
    """文件操作工具"""

    def __init__(self, config=None, logger=None):
        self.config = config
        self.logger = logger
        self._init_outputs_dir()

    def _init_outputs_dir(self):
        """初始化outputs目录"""
        base_dir = getattr(self.config, 'BASE_DIR', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self.outputs_dir = os.path.join(base_dir, "outputs")
        if not os.path.exists(self.outputs_dir):
            os.makedirs(self.outputs_dir)

    def read_file(self, file_path: str) -> Dict[str, Any]:
        """读取指定路径的文件

        Args:
            file_path: 文件路径

        Returns:
            文件内容，根据文件类型返回不同格式
        """
        try:
            if not os.path.exists(file_path):
                return {'success': False, 'error': '文件不存在'}

            file_ext = os.path.splitext(file_path)[1].lower()

            if file_ext in ['.txt', '.md', '.py', '.json', '.xml', '.html', '.csv']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                return {
                    'success': True,
                    'file_path': file_path,
                    'file_type': 'text',
                    'content': content,
                }

            elif file_ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']:
                with open(file_path, 'rb') as f:
                    content = base64.b64encode(f.read()).decode('utf-8')
                return {
                    'success': True,
                    'file_path': file_path,
                    'file_type': 'image',
                    'content': content,
                    'encoding': 'base64',
                }

            elif file_ext in ['.mp4', '.avi', '.mov', '.webm', '.mkv']:
                with open(file_path, 'rb') as f:
                    content = base64.b64encode(f.read()).decode('utf-8')
                return {
                    'success': True,
                    'file_path': file_path,
                    'file_type': 'video',
                    'content': content,
                    'encoding': 'base64',
                }

            elif file_ext in ['.pdf']:
                with open(file_path, 'rb') as f:
                    content = base64.b64encode(f.read()).decode('utf-8')
                return {
                    'success': True,
                    'file_path': file_path,
                    'file_type': 'pdf',
                    'content': content,
                    'encoding': 'base64',
                }

            else:
                with open(file_path, 'rb') as f:
                    content = base64.b64encode(f.read()).decode('utf-8')
                return {
                    'success': True,
                    'file_path': file_path,
                    'file_type': 'binary',
                    'content': content,
                    'encoding': 'base64',
                }

        except Exception as e:
            if self.logger:
                self.logger.error(f"读取文件失败 {file_path}: {e}")
            return {'success': False, 'error': str(e)}

    def write_file(self, content: str, filename: str, subdir: str = "") -> Dict[str, Any]:
        """将内容写入outputs文件夹

        Args:
            content: 要写入的内容
            filename: 文件名
            subdir: 子目录（可选）

        Returns:
            写入结果
        """
        try:
            target_dir = self.outputs_dir
            if subdir:
                target_dir = os.path.join(target_dir, subdir)
                os.makedirs(target_dir, exist_ok=True)

            file_path = os.path.join(target_dir, filename)

            real_path = os.path.realpath(file_path)
            real_outputs = os.path.realpath(self.outputs_dir)

            if not real_path.startswith(real_outputs):
                return {
                    'success': False,
                    'error': '安全限制：只允许写入outputs文件夹',
                }

            file_ext = os.path.splitext(filename)[1].lower()

            if file_ext in ['.txt', '.md', '.py', '.json', '.xml', '.html', '.csv']:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
            else:
                try:
                    decoded_content = base64.b64decode(content)
                    with open(file_path, 'wb') as f:
                        f.write(decoded_content)
                except:
                    with open(file_path, 'wb') as f:
                        f.write(content.encode('utf-8'))

            return {
                'success': True,
                'file_path': file_path,
                'filename': filename,
                'subdir': subdir,
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"写入文件失败 {filename}: {e}")
            return {'success': False, 'error': str(e)}

    def search_files(self, keyword: str, search_path: str = None, limit: int = 20) -> Dict[str, Any]:
        """在指定路径的文件中搜索关键词（类似grep）

        Args:
            keyword: 搜索关键词
            search_path: 搜索路径，默认为项目根目录
            limit: 返回匹配条数限制

        Returns:
            包含匹配结果的字典
        """
        if search_path is None:
            search_path = getattr(self.config, 'BASE_DIR', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

        if not os.path.exists(search_path):
            return {'success': False, 'error': '搜索路径不存在'}

        results = []
        total_matches = 0

        try:
            for root, dirs, files in os.walk(search_path):
                dirs[:] = [d for d in dirs if d not in ['__pycache__', '.git', 'node_modules', 'models', 'uploads', 'memory', 'logs', 'data']]

                for filename in files:
                    if total_matches >= limit:
                        break

                    file_ext = os.path.splitext(filename)[1].lower()
                    if file_ext not in ['.txt', '.md', '.py', '.json', '.xml', '.html', '.csv', '.yaml', '.yml']:
                        continue

                    file_path = os.path.join(root, filename)

                    try:
                        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                            lines = f.readlines()

                        for line_num, line in enumerate(lines, 1):
                            if keyword in line:
                                relative_path = os.path.relpath(file_path, search_path)
                                results.append({
                                    'file_path': relative_path,
                                    'line_number': line_num,
                                    'line_content': line.strip(),
                                })
                                total_matches += 1
                                if total_matches >= limit:
                                    break

                    except Exception as e:
                        if self.logger:
                            self.logger.warning(f"读取文件 {file_path} 失败: {e}")
                        continue

                if total_matches >= limit:
                    break

            return {
                'success': True,
                'keyword': keyword,
                'search_path': search_path,
                'results': results,
                'total': len(results),
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"搜索文件失败: {e}")
            return {'success': False, 'error': str(e)}

    def list_files(self, dir_path: str = None, pattern: str = "*") -> Dict[str, Any]:
        """列出指定目录下的文件

        Args:
            dir_path: 目录路径，默认为项目根目录
            pattern: 文件匹配模式，默认"*"

        Returns:
            包含文件列表的字典
        """
        if dir_path is None:
            dir_path = getattr(self.config, 'BASE_DIR', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

        if not os.path.exists(dir_path):
            return {'success': False, 'error': '目录不存在'}

        try:
            import fnmatch

            files = []
            for root, dirs, filenames in os.walk(dir_path):
                dirs[:] = [d for d in dirs if d not in ['__pycache__', '.git']]

                for filename in filenames:
                    if fnmatch.fnmatch(filename, pattern):
                        relative_path = os.path.relpath(os.path.join(root, filename), dir_path)
                        files.append(relative_path)

            return {
                'success': True,
                'dir_path': dir_path,
                'pattern': pattern,
                'files': files,
                'total': len(files),
            }

        except Exception as e:
            if self.logger:
                self.logger.error(f"列出文件失败: {e}")
            return {'success': False, 'error': str(e)}
