#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SQLite数据库管理器模块

负责Zero AD系统所有持久化数据的存储与管理，基于SQLite实现。
包含检测记录、检测结果、故障库、漏报库、误报库、内容数据等多张业务表。
"""

import sqlite3
import os
from typing import Optional, Dict, Any, List


class DatabaseManager:
    """
    SQLite数据库管理器

    封装SQLite数据库的连接、表初始化、数据增删改查等操作，
    为上层业务模块提供统一的数据库访问接口。

    数据库表设计说明：
    =========================================
    1. detection_records（检测动作表）
       用途：记录每次检测动作的元数据
       核心字段：
         - id: 主键，自增
         - timestamp: 检测时间戳，唯一标识一次检测
         - detect_type: 检测类型（如图片检测、视频检测等）
         - detect_duration: 检测耗时（秒）
         - total_count: 检测样本总数
         - abnormal_count: 异常样本数
         - normal_count: 正常样本数
         - created_at: 创建时间

    2. detection_results（检测结果表）
       用途：临时存储单次检测的所有结果，不作为正式样本库
       核心字段：
         - id: 主键，自增
         - timestamp: 关联检测动作的时间戳
         - file_name: 检测文件名
         - status: 检测状态（异常/正常/unknown）
         - confidence: 置信度（0.0~1.0）
         - description: 检测结果描述
         - bbox: 检测框坐标（JSON格式）
         - image_path: 原始图片路径
         - result_image_path: 结果标注图片路径
         - method: 检测方法
         - process_log: 处理日志
       关联：通过 timestamp 外键关联 detection_records 表

    3. fault_library（故障库表）
       用途：存储经人工确认的故障/异常样本，作为正样本库
       核心字段：
         - id: 主键，自增
         - timestamp: 来源检测时间戳
         - file_name: 文件名
         - status: 状态（默认为异常）
         - confidence: 置信度
         - description: 故障描述
         - bbox: 算法检测框
         - image_path: 原始图片路径
         - result_image_path: 结果图片路径
         - method: 检测方法
         - source: 来源（confirm-人工确认等）
         - user_bbox: 用户标注的检测框
       业务含义：经确认的真实故障样本，用于模型训练和算法优化

    4. missed_report_library（漏报库表）
       用途：存储算法漏检的样本（本应检出但未检出的异常）
       核心字段：
         - id: 主键，自增
         - timestamp: 来源检测时间戳
         - file_name: 文件名
         - status: 固定为"异常"
         - confidence: 置信度
         - description: 漏报描述
         - bbox: 算法检测框（可能为空）
         - image_path: 原始图片路径
         - result_image_path: 结果图片路径
         - method: 检测方法
         - user_bbox: 用户标注的真实故障框
       业务含义：用于分析算法漏检原因，提升召回率

    5. false_alarm_library（误报库表）
       用途：存储算法误报的样本（误判为异常的正常样本）
       核心字段：
         - id: 主键，自增
         - timestamp: 来源检测时间戳
         - file_name: 文件名
         - status: 固定为"正常"
         - confidence: 置信度
         - description: 误报描述
         - bbox: 算法误报的检测框
         - image_path: 原始图片路径
         - result_image_path: 结果图片路径
         - method: 检测方法
       业务含义：用于分析算法误报原因，提升准确率

    6. content_items（内容表）
       用途：存储笑话、典故等展示内容
       核心字段：
         - id: 主键，自增
         - type: 内容类型（joke-笑话, allusion-典故等）
         - content: 内容文本
         - used_count: 使用次数
       业务含义：为系统提供随机展示的内容素材
    =========================================
    """

    def __init__(self, db_path: str = None):
        """
        初始化数据库管理器

        Args:
            db_path: SQLite数据库文件路径，默认为None（从配置获取）

        执行流程：
            1. 如果db_path为None，从配置对象获取默认路径
            2. 保存数据库文件路径
            3. 确保数据库所在目录存在
            4. 初始化数据库表结构
        """
        if db_path is None:
            from config import get_config
            config = get_config("default")
            db_path = config.DATABASE_PATH
        self.db_path = db_path
        # 确保数据库文件所在的目录存在
        self._ensure_dir()
        # 初始化所有数据库表
        self._init_tables()

    def _ensure_dir(self):
        """
        确保数据库文件所在目录存在

        如果目录不存在则递归创建，使用exist_ok=True避免目录已存在时报错。
        当db_path只包含文件名（无目录部分）时，不执行任何操作。
        """
        # 提取数据库文件的目录路径
        dir_path = os.path.dirname(self.db_path)
        # 如果目录路径非空，则创建目录
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

    def _init_tables(self):
        """
        初始化数据库表结构

        创建所有业务表（如果不存在），包括：
        - detection_records: 检测动作表
        - detection_results: 检测结果表
        - fault_library: 故障库表
        - missed_report_library: 漏报库表
        - false_alarm_library: 误报库表
        - content_items: 内容表

        使用 CREATE TABLE IF NOT EXISTS 保证幂等性，
        即多次调用不会报错，也不会重复创建表。
        """
        # 建立数据库连接，with语句会自动关闭连接
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # ========== 检测动作表：记录每次检测的整体信息 ==========
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detection_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL UNIQUE,
                    detect_type TEXT NOT NULL,
                    detect_duration REAL DEFAULT 0.0,
                    total_count INTEGER DEFAULT 0,
                    abnormal_count INTEGER DEFAULT 0,
                    normal_count INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # ========== 检测结果表：临时存储单次检测的明细结果 ==========
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detection_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL DEFAULT 0.0,
                    description TEXT,
                    bbox TEXT,
                    image_path TEXT,
                    result_image_path TEXT,
                    method TEXT,
                    process_log TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (timestamp) REFERENCES detection_records(timestamp)
                )
            """)

            # ========== 故障库表：经确认的故障样本库 ==========
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS fault_library (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL DEFAULT 0.0,
                    description TEXT,
                    bbox TEXT,
                    image_path TEXT,
                    result_image_path TEXT,
                    method TEXT,
                    source TEXT DEFAULT 'confirm',
                    user_bbox TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (timestamp) REFERENCES detection_records(timestamp)
                )
            """)

            # ========== 漏报库表：算法漏检的样本库 ==========
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS missed_report_library (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT '异常',
                    confidence REAL DEFAULT 0.0,
                    description TEXT,
                    bbox TEXT,
                    image_path TEXT,
                    result_image_path TEXT,
                    method TEXT,
                    user_bbox TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (timestamp) REFERENCES detection_records(timestamp)
                )
            """)

            # ========== 误报库表：算法误报的样本库 ==========
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS false_alarm_library (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT '正常',
                    confidence REAL DEFAULT 0.0,
                    description TEXT,
                    bbox TEXT,
                    image_path TEXT,
                    result_image_path TEXT,
                    method TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (timestamp) REFERENCES detection_records(timestamp)
                )
            """)

            # ========== 内容表：存储笑话/典故等展示内容 ==========
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS content_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    used_count INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # 提交所有表创建操作
            conn.commit()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """
        执行SQL语句（写操作通用方法）

        Args:
            sql: 要执行的SQL语句，支持参数化查询（使用?占位符）
            params: SQL参数元组，与sql中的?一一对应，默认为空元组

        Returns:
            sqlite3.Cursor: 执行后的游标对象，可通过lastrowid获取插入的ID

        Note:
            - 内部自动管理数据库连接的打开和关闭
            - 自动设置row_factory为sqlite3.Row，便于通过列名访问数据
            - 自动执行commit提交事务
        """
        with sqlite3.connect(self.db_path) as conn:
            # 设置行工厂，使查询结果可以通过列名访问
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            # 执行SQL语句，使用参数化查询防止SQL注入
            cursor.execute(sql, params)
            # 提交事务
            conn.commit()
            return cursor

    def fetch_one(self, sql: str, params: tuple = ()) -> Optional[Dict[str, Any]]:
        """
        获取单条查询结果

        Args:
            sql: 查询SQL语句
            params: 查询参数元组

        Returns:
            Optional[Dict[str, Any]]: 查询结果字典（键为列名）；
                                      若无结果则返回None
        """
        cursor = self.execute(sql, params)
        row = cursor.fetchone()
        # 将sqlite3.Row对象转换为普通字典
        if row:
            return dict(row)
        return None

    def fetch_all(self, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
        """
        获取多条查询结果

        Args:
            sql: 查询SQL语句
            params: 查询参数元组

        Returns:
            List[Dict[str, Any]]: 查询结果列表，每个元素为一条记录字典
        """
        cursor = self.execute(sql, params)
        rows = cursor.fetchall()
        # 将所有sqlite3.Row对象转换为字典
        return [dict(row) for row in rows]

    def insert_record(self, timestamp: str, data: Dict[str, Any]) -> int:
        """
        插入或更新检测记录（检测动作表）

        使用 INSERT OR REPLACE 语法，若timestamp已存在则更新原有记录。

        Args:
            timestamp: 检测时间戳，唯一标识一次检测动作
            data: 检测记录数据字典，可包含以下键：
                - detect_type: 检测类型
                - detect_duration: 检测耗时（秒）
                - total_count: 总样本数
                - abnormal_count: 异常数
                - normal_count: 正常数

        Returns:
            int: 插入或替换后的记录ID

        业务含义：
            每次执行检测任务后调用，记录本次检测的整体统计信息，
            用于后续历史查询和数据分析。
        """
        sql = """
            INSERT OR REPLACE INTO detection_records 
            (timestamp, detect_type, detect_duration, total_count, abnormal_count, normal_count)
            VALUES (?, ?, ?, ?, ?, ?)
        """
        cursor = self.execute(sql, (
            timestamp,
            data.get("detect_type", ""),
            data.get("detect_duration", 0.0),
            data.get("total_count", 0),
            data.get("abnormal_count", 0),
            data.get("normal_count", 0),
        ))
        return cursor.lastrowid

    def get_record(self, timestamp: str) -> Optional[Dict[str, Any]]:
        """
        根据时间戳获取检测记录

        Args:
            timestamp: 检测时间戳

        Returns:
            Optional[Dict[str, Any]]: 检测记录字典；不存在则返回None
        """
        return self.fetch_one(
            "SELECT * FROM detection_records WHERE timestamp = ?",
            (timestamp,)
        )

    def insert_result(self, timestamp: str, result: Dict[str, Any]) -> int:
        """
        插入单条检测结果（检测结果表）

        Args:
            timestamp: 所属检测动作的时间戳
            result: 检测结果数据字典，可包含以下键：
                - file_name: 文件名
                - status: 检测状态（异常/正常/unknown）
                - confidence: 置信度
                - description: 结果描述
                - bbox: 检测框坐标
                - image_path: 原始图片路径
                - result_image_path: 结果图片路径
                - method: 检测方法
                - process_log: 处理日志

        Returns:
            int: 插入的记录ID

        业务含义：
            检测过程中每个样本的检测结果，临时存储在detection_results表中，
            用于本次检测结果的展示。经人工确认后，可转入故障库/漏报库/误报库。
        """
        sql = """
            INSERT INTO detection_results 
            (timestamp, file_name, status, confidence, description, bbox, image_path, result_image_path, method, process_log)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = self.execute(sql, (
            timestamp,
            result.get("file_name", ""),
            result.get("status", "unknown"),
            result.get("confidence", 0.0),
            result.get("description", ""),
            result.get("bbox", ""),
            result.get("image_path", ""),
            result.get("result_image_path", ""),
            result.get("method", ""),
            result.get("process_log", ""),
        ))
        return cursor.lastrowid

    def get_results(self, timestamp: str) -> List[Dict[str, Any]]:
        """
        获取指定检测动作的所有检测结果

        Args:
            timestamp: 检测动作时间戳

        Returns:
            List[Dict[str, Any]]: 检测结果列表，按ID升序排列
        """
        return self.fetch_all(
            "SELECT * FROM detection_results WHERE timestamp = ? ORDER BY id",
            (timestamp,)
        )

    def insert_content(self, content_type: str, content: str) -> int:
        """
        插入内容项（笑话/典故等）

        Args:
            content_type: 内容类型（如"joke"表示笑话，"allusion"表示典故）
            content: 内容文本

        Returns:
            int: 插入的记录ID
        """
        sql = "INSERT INTO content_items (type, content) VALUES (?, ?)"
        cursor = self.execute(sql, (content_type, content))
        return cursor.lastrowid

    def get_unused_content(self, content_type: str) -> Optional[Dict[str, Any]]:
        """
        获取随机内容项，避免重复

        从指定类型的内容中随机选取一条，并将其使用次数+1。

        Args:
            content_type: 内容类型

        Returns:
            Optional[Dict[str, Any]]: 内容项字典；无内容时返回None

        Deprecated:
            功能与 get_random_content 完全相同，建议使用 get_random_content
        """
        # 随机选取一条指定类型的内容
        content = self.fetch_one(
            "SELECT * FROM content_items WHERE type = ? ORDER BY RANDOM() LIMIT 1",
            (content_type,)
        )
        # 如果获取到内容，将其使用次数加1
        if content:
            self.execute(
                "UPDATE content_items SET used_count = used_count + 1 WHERE id = ?",
                (content["id"],)
            )
        return content

    def get_random_content(self, content_type: str) -> Optional[Dict[str, Any]]:
        """
        获取随机内容项

        从指定类型的内容中随机选取一条，并将其使用次数+1。

        Args:
            content_type: 内容类型

        Returns:
            Optional[Dict[str, Any]]: 内容项字典；无内容时返回None

        业务含义：
            用于系统需要随机展示内容（如休息时的笑话、典故）的场景，
            每次调用会增加used_count计数，便于统计内容使用频率。
        """
        # 使用SQLite的RANDOM()函数随机排序后取第一条
        content = self.fetch_one(
            "SELECT * FROM content_items WHERE type = ? ORDER BY RANDOM() LIMIT 1",
            (content_type,)
        )
        # 更新使用次数
        if content:
            self.execute(
                "UPDATE content_items SET used_count = used_count + 1 WHERE id = ?",
                (content["id"],)
            )
        return content

    def get_next_content(self, content_type: str, last_id: int = 0) -> Optional[Dict[str, Any]]:
        """
        按ID顺序获取下一条内容（遍历模式）

        按照内容ID从小到大依次获取，实现轮播/遍历效果。
        当到达末尾时，会尝试从第一条重新开始。

        Args:
            content_type: 内容类型
            last_id: 上一次获取的内容ID，用于确定下一条的起始位置

        Returns:
            Optional[Dict[str, Any]]: 下一条内容项字典；
                                      若已遍历完一轮且无新内容则返回None

        业务含义：
            用于需要按固定顺序展示内容的场景，确保每条内容都能被展示到，
            避免随机模式下某些内容长期不被展示的问题。
        """
        # 查找ID大于last_id的第一条内容（按ID升序）
        content = self.fetch_one(
            "SELECT * FROM content_items WHERE type = ? AND id > ? ORDER BY id ASC LIMIT 1",
            (content_type, last_id)
        )
        if content:
            # 更新使用次数并返回
            self.execute(
                "UPDATE content_items SET used_count = used_count + 1 WHERE id = ?",
                (content["id"],)
            )
            return content
        
        # 如果没有找到下一条，说明已经到末尾，尝试从第一条重新开始
        first_content = self.fetch_one(
            "SELECT * FROM content_items WHERE type = ? ORDER BY id ASC LIMIT 1",
            (content_type,)
        )
        # 只有当第一条内容的ID大于last_id时才返回（避免初始状态下last_id=0的误判）
        if first_content and first_content["id"] > last_id:
            self.execute(
                "UPDATE content_items SET used_count = used_count + 1 WHERE id = ?",
                (first_content["id"],)
            )
            return first_content
        
        # 没有更多内容
        return None

    def get_content_count(self, content_type: str) -> int:
        """
        获取指定类型的内容项数量

        Args:
            content_type: 内容类型

        Returns:
            int: 该类型的内容项总数
        """
        result = self.fetch_one(
            "SELECT COUNT(*) as count FROM content_items WHERE type = ?",
            (content_type,)
        )
        return result["count"] if result else 0

    def insert_fault(self, timestamp: str, result: Dict[str, Any]) -> int:
        """
        插入故障库记录

        将经人工确认的故障样本存入故障库，作为正样本用于模型训练。

        Args:
            timestamp: 来源检测动作的时间戳
            result: 故障样本数据字典，可包含以下键：
                - file_name: 文件名
                - status: 状态（默认为"异常"）
                - confidence: 置信度
                - description: 故障描述
                - bbox: 算法检测框
                - image_path: 原始图片路径
                - result_image_path: 结果图片路径
                - method: 检测方法
                - source: 来源（默认"confirm"表示人工确认）
                - user_bbox: 用户标注的检测框

        Returns:
            int: 插入的记录ID

        业务含义：
            用户确认某条检测结果为真实故障后调用此方法，
            将样本从临时检测结果表移入正式的故障样本库。
        """
        sql = """
            INSERT INTO fault_library 
            (timestamp, file_name, status, confidence, description, bbox, image_path, result_image_path, method, source, user_bbox)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = self.execute(sql, (
            timestamp,
            result.get("file_name", ""),
            result.get("status", "异常"),
            result.get("confidence", 0.0),
            result.get("description", ""),
            result.get("bbox", ""),
            result.get("image_path", ""),
            result.get("result_image_path", ""),
            result.get("method", ""),
            result.get("source", "confirm"),
            result.get("user_bbox", ""),
        ))
        return cursor.lastrowid

    def insert_missed_report(self, timestamp: str, result: Dict[str, Any]) -> int:
        """
        插入漏报库记录

        将算法漏检的样本存入漏报库，用于分析漏检原因、提升召回率。

        Args:
            timestamp: 来源检测动作的时间戳
            result: 漏报样本数据字典，可包含以下键：
                - file_name: 文件名
                - confidence: 置信度
                - description: 漏报描述
                - bbox: 算法检测框（可能为空）
                - image_path: 原始图片路径
                - result_image_path: 结果图片路径
                - method: 检测方法
                - user_bbox: 用户标注的真实故障框

        Returns:
            int: 插入的记录ID

        业务含义：
            用户发现某张图片有故障但算法未检出时调用此方法，
            将漏报样本存入漏报库，用于后续算法优化。
            status字段固定为"异常"，因为漏报的本质是真实存在的异常未被检出。
        """
        sql = """
            INSERT INTO missed_report_library 
            (timestamp, file_name, status, confidence, description, bbox, image_path, result_image_path, method, user_bbox)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = self.execute(sql, (
            timestamp,
            result.get("file_name", ""),
            "异常",  # 漏报库的状态固定为异常：漏报的是真实异常
            result.get("confidence", 0.0),
            result.get("description", ""),
            result.get("bbox", ""),
            result.get("image_path", ""),
            result.get("result_image_path", ""),
            result.get("method", ""),
            result.get("user_bbox", ""),
        ))
        return cursor.lastrowid

    def insert_false_alarm(self, timestamp: str, result: Dict[str, Any]) -> int:
        """
        插入误报库记录

        将算法误报的样本存入误报库，用于分析误报原因、提升准确率。

        Args:
            timestamp: 来源检测动作的时间戳
            result: 误报样本数据字典，可包含以下键：
                - file_name: 文件名
                - confidence: 置信度
                - description: 误报描述
                - bbox: 算法误报的检测框
                - image_path: 原始图片路径
                - result_image_path: 结果图片路径
                - method: 检测方法

        Returns:
            int: 插入的记录ID

        业务含义：
            用户确认某条异常检测结果是误报（实际为正常）时调用此方法，
            将误报样本存入误报库，用于后续算法优化。
            status字段固定为"正常"，因为误报的本质是正常样本被误判为异常。
        """
        sql = """
            INSERT INTO false_alarm_library 
            (timestamp, file_name, status, confidence, description, bbox, image_path, result_image_path, method)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = self.execute(sql, (
            timestamp,
            result.get("file_name", ""),
            "正常",  # 误报库的状态固定为正常：误报是把正常判成异常
            result.get("confidence", 0.0),
            result.get("description", ""),
            result.get("bbox", ""),
            result.get("image_path", ""),
            result.get("result_image_path", ""),
            result.get("method", ""),
        ))
        return cursor.lastrowid

    def get_fault_library(self) -> List[Dict[str, Any]]:
        """
        获取故障库所有记录

        Returns:
            List[Dict[str, Any]]: 故障库记录列表，按创建时间倒序排列（最新的在前）
        """
        return self.fetch_all(
            "SELECT * FROM fault_library ORDER BY created_at DESC"
        )

    def get_missed_report_library(self) -> List[Dict[str, Any]]:
        """
        获取漏报库所有记录

        Returns:
            List[Dict[str, Any]]: 漏报库记录列表，按创建时间倒序排列
        """
        return self.fetch_all(
            "SELECT * FROM missed_report_library ORDER BY created_at DESC"
        )

    def get_false_alarm_library(self) -> List[Dict[str, Any]]:
        """
        获取误报库所有记录

        Returns:
            List[Dict[str, Any]]: 误报库记录列表，按创建时间倒序排列
        """
        return self.fetch_all(
            "SELECT * FROM false_alarm_library ORDER BY created_at DESC"
        )

    def get_all_detection_records(self) -> List[Dict[str, Any]]:
        """
        获取所有检测动作记录

        Returns:
            List[Dict[str, Any]]: 检测动作记录列表，按创建时间倒序排列
        """
        return self.fetch_all(
            "SELECT * FROM detection_records ORDER BY created_at DESC"
        )
