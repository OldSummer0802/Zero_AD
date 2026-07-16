#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置基类模块

定义应用程序的基础配置类 BaseConfig，包含所有配置项的默认值和初始化逻辑。
该模块是整个配置系统的基石，所有环境特定的配置类都继承自此类。

主要功能：
- 从 JSON 配置文件加载配置项
- 定义 Flask 应用的基础配置（主机、端口、调试模式等）
- 配置文件上传相关的参数（最大内容长度、表单数量等）
- 设置目录结构（上传目录、日志目录、模型目录等）
- 配置模拟检测相关的参数（异常/正常描述、判定概率）
- 配置日志格式和级别
- 配置 Patchcore 模型参数
- 配置 Grounding DINO 模型参数
- 配置 Qwen-VL 模型参数
- 配置提示词目录和等待内容切换间隔
- 支持环境变量覆盖配置
"""

import os
import json
from typing import Dict, Any, List


class BaseConfig:
    """
    配置基类，定义所有配置项的默认值和接口规范。

    所有环境特定的配置类（开发、测试、生产）都应继承此类，
    并根据需要覆盖相应的配置项。该类在初始化时会自动设置
    基于项目根目录的相关路径，并初始化模拟检测所需的描述文本。

    属性说明按功能模块分组：
    - Flask 应用配置
    - 请求配置
    - 目录配置
    - 模拟检测配置
    - 日志配置
    - Patchcore 模型配置
    - Grounding DINO 配置
    - Qwen-VL 配置
    - 提示词配置
    - 等待内容配置
    """

    # ===== Flask 应用配置 =====
    HOST: str = "0.0.0.0"
    """
    Flask 应用监听的主机地址。
    默认值 "0.0.0.0" 表示监听所有网络接口，允许外部访问。
    """

    PORT: int = 5000
    """
    Flask 应用监听的端口号。
    默认值为 5000，是 Flask 应用的标准默认端口。
    """

    DEBUG: bool = True
    """
    Flask 调试模式开关。
    True 表示开启调试模式，开发时使用，代码变更自动重启，错误时显示调试信息。
    生产环境必须设置为 False。
    """

    MAX_CONTENT_LENGTH: int = 10 * 1024 * 1024 * 1024  # 10GB
    """
    请求体最大内容长度限制。
    用于限制上传文件的总大小，默认为 10GB，支持大文件上传。
    """

    # ===== 请求配置 =====
    MAX_FORM_PARTS: int = 100000  # 支持十万张单图
    """
    表单最大部件数量。
    限制 multipart/form-data 请求中的部件数量，默认为 10 万，支持批量图片上传。
    """

    MAX_FORM_MEMORY_SIZE: int = 400 * 1024 * 1024  # 400MB
    """
    表单数据内存缓冲区大小。
    超过此大小的表单数据将被写入临时文件，默认为 400MB。
    """

    # ===== 目录配置 =====
    BASE_DIR: str = ""
    """
    项目根目录的绝对路径。
    在 __init__ 方法中根据当前文件位置自动计算得出。
    """

    UPLOADS_DIR: str = ""
    """
    上传文件存储目录。
    用户上传的图片等文件将保存在此目录下，默认为 BASE_DIR/uploads。
    """

    LOGS_DIR: str = ""
    """
    日志文件存储目录。
    应用程序的日志文件将保存在此目录下，默认为 BASE_DIR/logs。
    """

    DATABASE_PATH: str = ""
    """
    SQLite数据库文件路径。
    默认为 BASE_DIR/data/database.sqlite。
    """

    PROMPTS_DIR: str = ""
    """
    提示词模板文件存储目录。
    默认为 BASE_DIR/prompts，存放各类 AI 模型使用的提示词模板。
    """

    # ===== 模拟检测配置 =====
    ABNORMAL_DESCS: list = []
    """
    模拟检测异常结果的描述文本列表。
    当模拟检测判定为异常时，随机从此列表中选取一条作为检测结果描述。
    """

    NORMAL_DESCS: list = []
    """
    模拟检测正常结果的描述文本列表。
    当模拟检测判定为正常时，随机从此列表中选取一条作为检测结果描述。
    """

    ABNORMAL_PROBABILITY: float = 0.3  # 30% 概率判定为异常
    """
    模拟检测时判定为异常的概率。
    取值范围 0.0 ~ 1.0，默认为 0.3（即 30% 概率判定为异常）。
    """

    # ===== 日志配置 =====
    LOG_LEVEL: str = "INFO"
    """
    日志输出级别。
    可选值：DEBUG, INFO, WARNING, ERROR, CRITICAL。
    默认值为 INFO，表示输出 INFO 及以上级别的日志。
    """

    LOG_FORMAT: str = "%(asctime)s [%(levelname)s] %(module)s.%(funcName)s: %(message)s"
    """
    日志输出格式字符串。
    格式说明：
    - %(asctime)s: 日志时间
    - %(levelname)s: 日志级别
    - %(module)s: 模块名称
    - %(funcName)s: 函数/方法名称
    - %(message)s: 日志消息内容
    """

    LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
    """
    日志时间格式。
    格式为 年-月-日 时:分:秒，例如：2024-01-01 12:00:00。
    """

    # ===== Patchcore 模型配置 =====
    PATCHCORE_BACKBONE: str = "wide_resnet50_2"
    """
    Patchcore 模型使用的骨干网络名称。
    默认使用 wide_resnet50_2，这是一个在异常检测任务中表现优异的骨干网络。
    """

    PATCHCORE_NUM_NEIGHBORS: int = 6
    """
    Patchcore 模型中 K 近邻算法的邻居数量。
    用于计算异常分数时参考的最近邻数量，默认为 6。
    """

    PATCHCORE_CORESET_SAMPLING_RATIO: float = 0.05
    """
    Patchcore 模型的核心集采样比例。
    用于从训练特征中采样构建核心集，默认为 0.05（即 5%），
    以减少内存占用和计算量。
    """

    PATCHCORE_BATCH_SIZE: int = 16
    """
    Patchcore 模型推理时的批次大小。
    默认为 16，可根据显存大小调整。
    """

    PATCHCORE_SEED: int = 2026
    """
    Patchcore 模型随机种子。
    用于保证训练过程的可复现性，默认为 2026。
    """

    PATCHCORE_TEMP_DIR: str = "/tmp/patchcore_temp"
    """
    Patchcore 模型临时文件目录。
    用于存放训练过程中的临时文件，默认为 /tmp/patchcore_temp。
    """

    PATCHCORE_HIGH_THRESHOLD: float = 0.7
    """
    Patchcore 高置信度异常阈值。
    当异常分数高于此阈值时，判定为高置信度异常。
    """

    PATCHCORE_LOW_THRESHOLD: float = 0.4
    """
    Patchcore 低置信度异常阈值。
    当异常分数高于此阈值但低于高阈值时，判定为低置信度异常/疑似异常。
    """

    # ===== Grounding DINO 配置 =====
    GROUNDING_DINO_HOST: str = "localhost"
    """
    Grounding DINO 服务的主机地址。
    Grounding DINO 作为独立服务运行，此处配置服务地址。
    """

    GROUNDING_DINO_PORT: int = 8001
    """
    Grounding DINO 服务的端口号。
    默认端口为 8001。
    """

    GROUNDING_DINO_THRESHOLD: float = 0.3
    """
    Grounding DINO 的检测阈值。
    检测结果的置信度低于此阈值的目标将被过滤掉，默认为 0.3。
    """

    GROUNDING_DINO_MODEL_DIR: str = ""
    """
    Grounding DINO 模型文件存储目录。
    默认为 BASE_DIR/models/grounding-dino-tiny。
    """

    GROUNDING_DINO_HIGH_THRESHOLD: float = 0.5
    """
    Grounding DINO 高置信度检测阈值。
    置信度高于此阈值的检测结果视为高置信度。
    """

    GROUNDING_DINO_LOW_THRESHOLD: float = 0.4
    """
    Grounding DINO 低置信度检测阈值。
    置信度高于此阈值但低于高阈值的检测结果视为低置信度/疑似。
    """

    # ===== Qwen-VL 配置 =====
    QWEN_VL_HOST: str = "localhost"
    """
    Qwen-VL 多模态模型服务的主机地址。
    Qwen-VL 作为独立服务运行，用于图像理解和描述生成。
    """

    QWEN_VL_PORT: int = 23333
    """
    Qwen-VL 服务的端口号。
    默认端口为 23333。
    """

    QWEN_VL_TIMEOUT: int = 60
    """
    Qwen-VL 服务请求超时时间（秒）。
    默认为 60 秒，超时后将抛出异常。
    """

    QWEN_VL_ABNORMAL_CONFIDENCE: float = 1.0
    """
    Qwen-VL 判定异常的置信度阈值。
    """

    # ===== ASR语音识别服务配置 =====
    ASR_HOST: str = "localhost"
    """
    ASR语音识别服务的主机地址。
    ASR作为独立服务运行，此处配置服务地址。
    """

    ASR_PORT: int = 8002
    """
    ASR语音识别服务的端口号。
    默认端口为8002。
    """

    ASR_TIMEOUT: int = 30
    """
    ASR服务请求超时时间（秒）。
    默认为30秒，超时后将抛出异常。
    """

    ASR_MODEL_DIR: str = ""
    """
    ASR模型文件存储目录。
    默认为BASE_DIR/models/SenseVoiceSmall。
    """

    # ===== 等待内容配置 =====
    WAITING_CONTENT_INTERVAL: int = 10  # 自动切换间隔（秒）
    """
    等待页面内容自动切换的时间间隔（秒）。
    默认为 10 秒，用于前端展示等待动画时的内容轮换。
    """

    def _load_json_config(self) -> Dict[str, Any]:
        """从 JSON 配置文件加载配置"""
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config",
            "config.json",
        )
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _apply_env_overrides(self, config_data: Dict[str, Any]) -> Dict[str, Any]:
        """应用环境变量覆盖配置"""
        overrides = {
            "flask": {
                "HOST": "APP_HOST",
                "PORT": "APP_PORT",
                "DEBUG": "APP_DEBUG",
            },
            "qwen_vl": {
                "QWEN_VL_HOST": "QWEN_VL_HOST",
                "QWEN_VL_PORT": "QWEN_VL_PORT",
            },
            "grounding_dino": {
                "GROUNDING_DINO_HOST": "GROUNDING_DINO_HOST",
                "GROUNDING_DINO_PORT": "GROUNDING_DINO_PORT",
            },
            "asr": {
                "ASR_HOST": "ASR_HOST",
                "ASR_PORT": "ASR_PORT",
            },
        }
        for section, env_map in overrides.items():
            if section in config_data:
                for key, env_var in env_map.items():
                    env_value = os.environ.get(env_var)
                    if env_value is not None:
                        config_data[section][key] = (
                            int(env_value)
                            if env_value.isdigit()
                            else env_value.lower() == "true"
                            if env_value.lower() in ["true", "false"]
                            else env_value
                        )
        return config_data

    def __init__(self):
        """
        初始化配置基类。

        主要完成以下工作：
        1. 计算并设置项目根目录 BASE_DIR
        2. 从 JSON 配置文件加载配置
        3. 应用环境变量覆盖配置
        4. 设置目录结构（上传目录、日志目录、模型目录等）
        5. 设置所有配置项到实例属性

        所有路径配置都基于当前文件位置自动计算，确保在不同部署环境下都能正确工作。
        """
        # 设置基础目录
        self.BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        self.UPLOADS_DIR = os.path.join(self.BASE_DIR, "uploads")

        self.LOGS_DIR = os.path.join(self.BASE_DIR, "logs")

        self.DATABASE_PATH = os.path.join(self.BASE_DIR, "data", "database.sqlite")

        self.PROMPTS_DIR = os.path.join(self.BASE_DIR, "prompts")

        self.AGENT_MEMORY_DIR = os.path.join(self.BASE_DIR, "memory")

        # 加载 JSON 配置
        config_data = self._load_json_config()
        config_data = self._apply_env_overrides(config_data)

        # 应用 Flask 配置
        flask_config = config_data.get("flask", {})
        self.HOST = flask_config.get("HOST", "0.0.0.0")
        self.PORT = flask_config.get("PORT", 5000)
        self.DEBUG = flask_config.get("DEBUG", True)
        self.MAX_CONTENT_LENGTH = flask_config.get("MAX_CONTENT_LENGTH", 10 * 1024 * 1024 * 1024)

        # 应用请求配置
        request_config = config_data.get("request", {})
        self.MAX_FORM_PARTS = request_config.get("MAX_FORM_PARTS", 100000)
        self.MAX_FORM_MEMORY_SIZE = request_config.get("MAX_FORM_MEMORY_SIZE", 400 * 1024 * 1024)

        # 应用模拟检测配置
        simulation_config = config_data.get("simulation", {})
        self.ABNORMAL_PROBABILITY = simulation_config.get("ABNORMAL_PROBABILITY", 0.3)
        self.ABNORMAL_DESCS = simulation_config.get(
            "ABNORMAL_DESCS",
            [
                "检测到设备表面存在明显裂纹和磨损痕迹，符合预设的异常模式",
                "发现设备部件有变形和腐蚀迹象，不符合正常状态",
                "检测到关键部件出现划痕和异物附着，可能影响运行性能",
                "表面漆层脱落，露出基底金属，属于外观缺陷",
                "检测到表面凹陷形变，超出公差范围",
            ],
        )
        self.NORMAL_DESCS = simulation_config.get(
            "NORMAL_DESCS",
            [
                "设备外观完整，无明显缺陷或异常痕迹",
                "设备各部件均处于良好状态，未发现异常情况",
                "检测结果良好，未发现异常",
                "外观完好，各项指标符合正常标准",
                "表面无划痕、无锈蚀，状态正常",
            ],
        )

        # 应用日志配置
        logging_config = config_data.get("logging", {})
        self.LOG_LEVEL = logging_config.get("LOG_LEVEL", "INFO")
        self.LOG_FORMAT = logging_config.get(
            "LOG_FORMAT", "%(asctime)s [%(levelname)s] %(module)s.%(funcName)s: %(message)s"
        )
        self.LOG_DATE_FORMAT = logging_config.get("LOG_DATE_FORMAT", "%Y-%m-%d %H:%M:%S")

        # 应用 Patchcore 配置
        patchcore_config = config_data.get("patchcore", {})
        self.PATCHCORE_BACKBONE = patchcore_config.get("PATCHCORE_BACKBONE", "wide_resnet50_2")
        self.PATCHCORE_NUM_NEIGHBORS = patchcore_config.get("PATCHCORE_NUM_NEIGHBORS", 6)
        self.PATCHCORE_CORESET_SAMPLING_RATIO = patchcore_config.get("PATCHCORE_CORESET_SAMPLING_RATIO", 0.05)
        self.PATCHCORE_BATCH_SIZE = patchcore_config.get("PATCHCORE_BATCH_SIZE", 16)
        self.PATCHCORE_SEED = patchcore_config.get("PATCHCORE_SEED", 2026)
        self.PATCHCORE_TEMP_DIR = patchcore_config.get("PATCHCORE_TEMP_DIR", "/tmp/patchcore_temp")
        self.PATCHCORE_HIGH_THRESHOLD = patchcore_config.get("PATCHCORE_HIGH_THRESHOLD", 0.7)
        self.PATCHCORE_LOW_THRESHOLD = patchcore_config.get("PATCHCORE_LOW_THRESHOLD", 0.4)

        # 应用 Grounding DINO 配置
        gd_config = config_data.get("grounding_dino", {})
        self.GROUNDING_DINO_HOST = gd_config.get("GROUNDING_DINO_HOST", "localhost")
        self.GROUNDING_DINO_PORT = gd_config.get("GROUNDING_DINO_PORT", 8001)
        self.GROUNDING_DINO_THRESHOLD = gd_config.get("GROUNDING_DINO_THRESHOLD", 0.3)
        self.GROUNDING_DINO_HIGH_THRESHOLD = gd_config.get("GROUNDING_DINO_HIGH_THRESHOLD", 0.6)
        self.GROUNDING_DINO_LOW_THRESHOLD = gd_config.get("GROUNDING_DINO_LOW_THRESHOLD", 0.4)
        self.GROUNDING_DINO_MODEL_DIR = os.path.join(self.BASE_DIR, "models", "grounding-dino-tiny")

        # 应用 Qwen-VL 配置
        qwen_vl_config = config_data.get("qwen_vl", {})
        self.QWEN_VL_HOST = qwen_vl_config.get("QWEN_VL_HOST", "localhost")
        self.QWEN_VL_PORT = qwen_vl_config.get("QWEN_VL_PORT", 23333)
        self.QWEN_VL_TIMEOUT = qwen_vl_config.get("QWEN_VL_TIMEOUT", 60)
        self.QWEN_VL_ABNORMAL_CONFIDENCE = qwen_vl_config.get("QWEN_VL_ABNORMAL_CONFIDENCE", 1.0)

        # 应用 ASR 配置
        asr_config = config_data.get("asr", {})
        self.ASR_HOST = asr_config.get("ASR_HOST", "localhost")
        self.ASR_PORT = asr_config.get("ASR_PORT", 8002)
        self.ASR_TIMEOUT = asr_config.get("ASR_TIMEOUT", 30)
        self.ASR_MODEL_DIR = os.path.join(self.BASE_DIR, "models", "SenseVoiceSmall")

        # 应用等待内容配置
        waiting_config = config_data.get("waiting", {})
        self.WAITING_CONTENT_INTERVAL = waiting_config.get("WAITING_CONTENT_INTERVAL", 10)

        # 应用智能体配置
        agent_config = config_data.get("agent", {})
        self.AGENT_SHORT_TERM_MEMORY_ROUNDS = agent_config.get("AGENT_SHORT_TERM_MEMORY_ROUNDS", 6)
        self.AGENT_HISTORY_ROUNDS = agent_config.get("AGENT_HISTORY_ROUNDS", 5)
        self.AGENT_MAX_MODEL_LEN = agent_config.get("AGENT_MAX_MODEL_LEN", 64000)
        self.AGENT_VL_PATCH_SIZE = agent_config.get("AGENT_VL_PATCH_SIZE", 14)
        self.AGENT_MEMORY_COMPRESS_THRESHOLD = agent_config.get("AGENT_MEMORY_COMPRESS_THRESHOLD", 0.5)
        self.AGENT_TOOL_TIMEOUT = agent_config.get("AGENT_TOOL_TIMEOUT", 60)
        self.AGENT_MODEL_TIMEOUT = agent_config.get("AGENT_MODEL_TIMEOUT", 300)
        self.AGENT_MODEL_MAX_RETRIES = agent_config.get("AGENT_MODEL_MAX_RETRIES", 3)
        self.AGENT_MODEL_RETRY_DELAY = agent_config.get("AGENT_MODEL_RETRY_DELAY", 2)
        self.AGENT_MAX_TOOL_CALL_ROUNDS = agent_config.get("AGENT_MAX_TOOL_CALL_ROUNDS", 5)
        self.MAX_HISTORY_ROUNDS = agent_config.get("MAX_HISTORY_ROUNDS", 5)
        self.AGENT_SLEEP_START_HOUR = agent_config.get("AGENT_SLEEP_START_HOUR", 22)
        self.AGENT_SLEEP_END_HOUR = agent_config.get("AGENT_SLEEP_END_HOUR", 4)
        self.AGENT_TOKENIZER_NAME = agent_config.get("AGENT_TOKENIZER_NAME", "Qwen/Qwen3-VL-8B-Instruct")
        self.AGENT_MEMORY_COMPRESS_RECENT_ROUNDS = agent_config.get("AGENT_MEMORY_COMPRESS_RECENT_ROUNDS", 3)
        self.AGENT_MEMORY_COMPRESS_MAX_TOKENS = agent_config.get("AGENT_MEMORY_COMPRESS_MAX_TOKENS", 512)
        self.AGENT_MEMORY_SEARCH_MAX_TOKENS = agent_config.get("AGENT_MEMORY_SEARCH_MAX_TOKENS", 100)
        self.AGENT_EMPTY_RESPONSE = agent_config.get("AGENT_EMPTY_RESPONSE", "呃，Zero走神了@_@，请重新对我说。")
        self.AGENT_TOOL_CALLING_MESSAGE = agent_config.get("AGENT_TOOL_CALLING_MESSAGE", "正在调用工具...")
        self.AGENT_ERROR_RESPONSE = agent_config.get("AGENT_ERROR_RESPONSE", "抱歉，我暂时无法回答，请稍后再试。")
        self.AGENT_TOOL_CALL_TAG = agent_config.get("AGENT_TOOL_CALL_TAG", "<tool_call>")
        self.AGENT_TOOL_CALL_END_TAG = agent_config.get("AGENT_TOOL_CALL_END_TAG", "</tool_call>")
        self.WEB_SEARCH_PROXY = agent_config.get("WEB_SEARCH_PROXY", "")
        self.AGENT_MODEL_PARAMS = agent_config.get(
            "AGENT_MODEL_PARAMS",
            {
                "model": "qwen3-vl",
                "temperature": 0.5,
                "max_tokens": 8192,
                "top_p": 0.5,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
            },
        )
        self.AGENT_TOOLS = agent_config.get("AGENT_TOOLS", [])
