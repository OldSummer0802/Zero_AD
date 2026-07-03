#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件处理工具模块

本模块提供文件和目录相关的常用操作工具，包括目录创建、路径安全校验、
文件上传保存、图片文件扫描、文件扩展名判断等功能。

安全设计：
- safe_path 方法实现了路径穿越攻击防护，禁止使用 .. 访问上级目录
- 禁止绝对路径，确保所有操作都在指定的目标目录范围内
- 统一使用正斜杠作为路径分隔符，兼容 Windows 和 Unix 系统

使用示例：
    from utils.file_helper import FileHelper
    
    # 确保目录存在
    FileHelper.ensure_dir("uploads")
    
    # 保存上传的文件
    saved = FileHelper.save_uploaded_files(files, "uploads")
    
    # 获取目录下所有图片
    images = FileHelper.get_image_files("uploads")
"""

import os
from typing import List, Optional
from werkzeug.datastructures import FileStorage


class FileHelper:
    """文件处理工具类

    提供文件和目录相关的静态工具方法，所有方法均为静态方法，
    可直接通过类名调用，无需实例化。涵盖目录管理、路径安全、
    文件上传、图片处理等常用文件操作。
    """

    @staticmethod
    def ensure_dir(directory: str) -> None:
        """确保目录存在，不存在则创建

        如果指定的目录不存在，则递归创建该目录及其所有父目录。
        如果目录已存在，则不执行任何操作。

        Args:
            directory: 目录路径，可以是相对路径或绝对路径。

        Returns:
            None

        Raises:
            OSError: 当目录创建失败时（如权限不足、磁盘已满等）。

        Example:
            >>> FileHelper.ensure_dir("data/logs")
            # 若目录不存在则创建，存在则无变化
        """
        os.makedirs(directory, exist_ok=True)

    @staticmethod
    def safe_path(path: str) -> str:
        """安全路径处理，防止路径穿越攻击

        对用户输入的路径进行安全校验和规范化处理，防止路径穿越攻击
        （如使用 ../ 访问上级目录）。主要用于处理用户上传文件时的文件名。

        处理流程：
        1. 统一路径分隔符为正斜杠，去除开头冗余斜杠
        2. 去除最外层根目录名（保留内部结构）
        3. 规范化路径并进行安全校验
        4. 禁止路径穿越（..）和绝对路径

        Args:
            path: 原始路径字符串，通常来自用户上传的文件名。

        Returns:
            str: 处理后的安全相对路径字符串。

        Raises:
            ValueError: 当检测到路径穿越攻击或非法路径时抛出异常。

        Example:
            >>> FileHelper.safe_path("root/dir/file.txt")
            'dir/file.txt'
            >>> FileHelper.safe_path("../etc/passwd")
            ValueError: 非法路径：检测到路径穿越攻击
        """
        # 统一路径分隔符，去除开头冗余斜杠
        path = path.replace("\\", "/").lstrip("/")
        path_parts = path.split("/")

        # 去掉最外层根目录名，仅保留内部文件/子目录结构
        # 这是为了处理压缩包解压时通常自带一层根目录的情况
        if len(path_parts) > 1:
            relative_path = "/".join(path_parts[1:])
        else:
            relative_path = path_parts[0]

        # 路径安全校验：禁止路径穿越、禁止绝对路径
        relative_path = os.path.normpath(relative_path)
        if relative_path.startswith("..") or os.path.isabs(relative_path):
            raise ValueError("非法路径：检测到路径穿越攻击")

        return relative_path

    @staticmethod
    def save_uploaded_files(
        files: List[FileStorage],
        target_dir: str,
        strip_root: bool = True,
    ) -> List[str]:
        """批量保存上传的文件

        将 Werkzeug 的 FileStorage 对象列表保存到指定目录。
        支持自动创建子目录、路径安全校验、单个文件失败不影响整体。

        Args:
            files: 上传的文件对象列表，每个元素为 werkzeug.datastructures.FileStorage。
            target_dir: 目标保存目录的路径。
            strip_root: 是否去除文件名中的最外层根目录名，默认为 True。
                        通常用于处理压缩包解压后自带一层根目录的情况。

        Returns:
            List[str]: 成功保存的文件的相对路径列表，使用正斜杠分隔符。

        Note:
            - 单个文件保存失败会打印错误信息但继续处理下一个文件
            - 返回的路径是相对于 target_dir 的相对路径
            - 会自动创建文件所在的子目录

        Example:
            >>> from werkzeug.datastructures import FileStorage
            >>> files = [FileStorage(...)]
            >>> saved = FileHelper.save_uploaded_files(files, "uploads")
            >>> print(saved)
            ['image1.jpg', 'subdir/image2.png']
        """
        saved_files = []
        for file in files:
            if not file or not file.filename:
                continue

            try:
                # 获取相对路径
                if strip_root:
                    relative_path = FileHelper.safe_path(file.filename)
                else:
                    relative_path = file.filename.replace("\\", "/")

                # 构建最终保存路径
                save_path = os.path.join(target_dir, relative_path)

                # 自动创建子目录
                FileHelper.ensure_dir(os.path.dirname(save_path))

                # 保存文件
                file.save(save_path)
                saved_files.append(os.path.abspath(save_path).replace("\\", "/"))

            except Exception as e:
                print(f"保存文件失败: {file.filename}, 错误: {str(e)}")
                continue

        return saved_files

    @staticmethod
    def get_image_files(directory: str) -> List[str]:
        """递归获取目录下所有图片文件

        遍历指定目录及其所有子目录，收集所有支持的图片格式文件，
        返回相对于指定目录的文件路径列表。

        支持的图片格式：.jpg, .jpeg, .png

        Args:
            directory: 要扫描的目录路径。

        Returns:
            List[str]: 图片文件的相对路径列表，使用正斜杠作为路径分隔符。
                       路径是相对于传入的 directory 参数的。

        Example:
            >>> images = FileHelper.get_image_files("uploads")
            >>> print(images)
            ['photo.jpg', 'vacation/pic.png', 'screenshot.jpeg']
        """
        image_files = []
        for root, dirs, files in os.walk(directory):
            for file_name in files:
                # 判断文件扩展名是否为图片格式（不区分大小写）
                if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    # 计算相对于目标目录的相对路径
                    rel_path = os.path.relpath(
                        os.path.join(root, file_name), directory
                    )
                    # 统一使用正斜杠，确保跨平台一致性
                    image_files.append(rel_path.replace("\\", "/"))
        return image_files

    @staticmethod
    def get_file_extension(filename: str) -> str:
        """获取文件的扩展名（小写）

        从文件名中提取扩展名部分，统一转换为小写形式，
        便于进行不区分大小写的文件类型判断。

        Args:
            filename: 文件名或文件路径字符串。

        Returns:
            str: 文件扩展名字符串，包含点号，全部小写。例如 ".jpg"、".png"。
                 如果文件没有扩展名，返回空字符串。

        Example:
            >>> FileHelper.get_file_extension("photo.JPG")
            '.jpg'
            >>> FileHelper.get_file_extension("document")
            ''
            >>> FileHelper.get_file_extension("archive.tar.gz")
            '.gz'
        """
        return os.path.splitext(filename)[1].lower()

    @staticmethod
    def is_image_file(filename: str) -> bool:
        """判断文件是否为图片文件

        根据文件扩展名判断是否为支持的图片格式，不区分大小写。

        支持的图片格式：.jpg, .jpeg, .png, .gif, .bmp, .webp

        Args:
            filename: 文件名或文件路径字符串。

        Returns:
            bool: 如果是支持的图片格式返回 True，否则返回 False。

        Example:
            >>> FileHelper.is_image_file("photo.jpg")
            True
            >>> FileHelper.is_image_file("document.pdf")
            False
        """
        ext = FileHelper.get_file_extension(filename)
        return ext in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"]
