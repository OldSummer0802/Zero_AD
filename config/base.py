#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置基类模块

定义应用程序的基础配置类 BaseConfig，包含所有配置项的默认值和初始化逻辑。
该模块是整个配置系统的基石，所有环境特定的配置类都继承自此类。

主要功能：
- 定义 Flask 应用的基础配置（主机、端口、调试模式等）
- 配置文件上传相关的参数（最大内容长度、表单数量等）
- 设置目录结构（上传目录、日志目录、模型目录等）
- 配置模拟检测相关的参数（异常/正常描述、判定概率）
- 配置日志格式和级别
- 配置 Patchcore 模型参数
- 配置 Grounding DINO 模型参数
- 配置 Qwen-VL 模型参数
- 配置提示词目录和等待内容切换间隔
"""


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

    def __init__(self):
        """
        初始化配置基类。

        主要完成以下工作：
        1. 计算并设置项目根目录 BASE_DIR
        2. 设置上传文件目录 UPLOADS_DIR
        3. 设置日志文件目录 LOGS_DIR
        4. 初始化模拟检测的异常描述列表 ABNORMAL_DESCS
        5. 初始化模拟检测的正常描述列表 NORMAL_DESCS
        6. 设置 Patchcore 模型相关配置
        7. 设置 Grounding DINO 模型相关配置及模型目录
        8. 设置 Qwen-VL 模型相关配置
        9. 设置提示词目录 PROMPTS_DIR
        10. 设置等待内容切换间隔 WAITING_CONTENT_INTERVAL

        所有路径配置都基于当前文件位置自动计算，确保在不同部署环境下都能正确工作。
        """
        import os

        # 设置基础目录
        self.BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        """
        项目根目录，通过当前文件路径向上两级计算得出。
        当前文件位于 config/base.py，向上两级即为项目根目录。
        """

        self.UPLOADS_DIR = os.path.join(self.BASE_DIR, "uploads")
        """
        上传文件存储目录，路径为 BASE_DIR/uploads。
        """

        self.LOGS_DIR = os.path.join(self.BASE_DIR, "logs")
        """
        日志文件存储目录，路径为 BASE_DIR/logs。
        """

        self.DATABASE_PATH = os.path.join(self.BASE_DIR, "data", "database.sqlite")
        """
        SQLite数据库文件路径，路径为 BASE_DIR/data/database.sqlite。
        """

        # 设置模拟检测描述
        self.ABNORMAL_DESCS = [
            "检测到设备表面存在明显裂纹和磨损痕迹，符合预设的异常模式",
            "发现设备部件有变形和腐蚀迹象，不符合正常状态",
            "检测到关键部件出现划痕和异物附着，可能影响运行性能",
            "表面漆层脱落，露出基底金属，属于外观缺陷",
            "检测到表面凹陷形变，超出公差范围",
        ]
        """
        模拟检测异常结果的描述文本列表。
        包含 5 条不同的异常描述，覆盖裂纹、磨损、腐蚀、划痕、漆层脱落、凹陷等常见缺陷类型。
        """

        self.NORMAL_DESCS = [
            "设备外观完整，无明显缺陷或异常痕迹",
            "设备各部件均处于良好状态，未发现异常情况",
            "检测结果良好，未发现异常",
            "外观完好，各项指标符合正常标准",
            "表面无划痕、无锈蚀，状态正常",
        ]
        """
        模拟检测正常结果的描述文本列表。
        包含 5 条不同的正常描述，从不同角度描述设备的良好状态。
        """

        # Patchcore模型配置
        self.PATCHCORE_BACKBONE = "wide_resnet50_2"
        """Patchcore 骨干网络名称，与类属性默认值一致。"""

        self.PATCHCORE_NUM_NEIGHBORS = 6
        """Patchcore K 近邻数量，与类属性默认值一致。"""

        self.PATCHCORE_CORESET_SAMPLING_RATIO = 0.05
        """Patchcore 核心集采样比例，与类属性默认值一致。"""

        self.PATCHCORE_BATCH_SIZE = 16
        """Patchcore 批处理大小，与类属性默认值一致。"""

        self.PATCHCORE_SEED = 2026
        """Patchcore 随机种子，与类属性默认值一致。"""

        self.PATCHCORE_TEMP_DIR = "/tmp/patchcore_temp"
        """Patchcore 临时文件目录，与类属性默认值一致。"""

        self.PATCHCORE_HIGH_THRESHOLD = 0.7
        """Patchcore 高置信度异常阈值，与类属性默认值一致。"""

        self.PATCHCORE_LOW_THRESHOLD = 0.4
        """Patchcore 低置信度异常阈值，与类属性默认值一致。"""

        # Grounding DINO配置
        self.GROUNDING_DINO_HOST = "localhost"
        """Grounding DINO 服务主机地址，与类属性默认值一致。"""

        self.GROUNDING_DINO_PORT = 8001
        """Grounding DINO 服务端口号，与类属性默认值一致。"""

        self.GROUNDING_DINO_THRESHOLD = 0.3
        """Grounding DINO 检测阈值，与类属性默认值一致。"""

        self.GROUNDING_DINO_MODEL_DIR = os.path.join(
            self.BASE_DIR, "models", "grounding-dino-tiny"
        )
        """
        Grounding DINO 模型文件目录。
        路径为 BASE_DIR/models/grounding-dino-tiny，存放 tiny 版本的模型文件。
        """

        self.GROUNDING_DINO_HIGH_THRESHOLD = 0.6
        """Grounding DINO 高置信度阈值，与类属性默认值一致。"""

        self.GROUNDING_DINO_LOW_THRESHOLD = 0.4
        """Grounding DINO 低置信度阈值，与类属性默认值一致。"""

        # Qwen-VL配置
        self.QWEN_VL_HOST = "localhost"
        """Qwen-VL 服务主机地址，与类属性默认值一致。"""

        self.QWEN_VL_PORT = 23333
        """Qwen-VL 服务端口号，与类属性默认值一致。"""

        self.QWEN_VL_TIMEOUT = 60
        """Qwen-VL 请求超时时间，与类属性默认值一致。"""

        self.QWEN_VL_ABNORMAL_CONFIDENCE = 1.0
        """Qwen-VL 异常判定置信度，与类属性默认值一致。"""

        # ASR语音识别服务配置
        self.ASR_HOST = "localhost"
        """ASR服务主机地址，与类属性默认值一致。"""

        self.ASR_PORT = 8002
        """ASR服务端口号，与类属性默认值一致。"""

        self.ASR_TIMEOUT = 30
        """ASR请求超时时间，与类属性默认值一致。"""

        self.ASR_MODEL_DIR = os.path.join(self.BASE_DIR, "models", "SenseVoiceSmall")
        """
        ASR模型文件目录。
        路径为BASE_DIR/models/SenseVoiceSmall。
        """

        # 提示词配置
        self.PROMPTS_DIR = os.path.join(self.BASE_DIR, "prompts")
        """
        提示词模板目录。
        路径为 BASE_DIR/prompts，存放各类 AI 模型的提示词模板文件。
        """

        # 等待内容配置
        self.WAITING_CONTENT_INTERVAL = 10  # 自动切换间隔（秒）
        """
        等待页面内容自动切换间隔，与类属性默认值一致。
        单位为秒，默认 10 秒切换一次等待提示内容。
        """

        # ===== 智能体配置 =====
        self.AGENT_SHORT_TERM_MEMORY_ROUNDS: int = 6
        """
        短期记忆保留的对话轮数。
        默认值为 6 轮，超过此轮数后会触发压缩机制。
        """

        self.AGENT_HISTORY_ROUNDS: int = 1
        """
        发送给大模型的历史对话轮数。
        默认值为 1 轮（用户消息+AI回复），可根据需求调整。
        """

        self.AGENT_MAX_MODEL_LEN: int = 64000
        """
        Qwen-VL 模型的最大上下文窗口大小（token数）。
        需要从模型服务启动时获取，这里设置默认值为64000（Qwen3-VL实际支持）。
        """

        self.AGENT_MEMORY_COMPRESS_THRESHOLD: float = 0.7
        """
        短期记忆压缩阈值。
        当短期记忆token数超过 MAX_MODEL_LEN 的此比例时，触发压缩。
        默认值为 0.7（70%）。
        """

        self.AGENT_TOOL_TIMEOUT: int = 60
        """
        工具调用超时时间（秒）。
        默认值为 60 秒。
        """

        self.AGENT_MODEL_TIMEOUT: int = 120
        """
        模型调用超时时间（秒）。
        默认值为 120 秒。
        """

        self.AGENT_MAX_TOOL_CALL_ROUNDS: int = 3
        """
        最大工具调用循环轮次。
        超过此轮次强制输出结果，避免死循环。
        默认值为 3 轮。
        """

        self.AGENT_SLEEP_START_HOUR: int = 22
        """
        长期记忆睡眠机制开始时间（小时）。
        默认值为 22 点（晚上10点）。
        """

        self.AGENT_SLEEP_END_HOUR: int = 4
        """
        长期记忆睡眠机制结束时间（小时）。
        默认值为 4 点（凌晨4点）。
        """

        self.AGENT_MEMORY_DIR: str = os.path.join(self.BASE_DIR, "memory")
        """
        记忆文件存储目录。
        存放 MEMORY.md 和对话记录 JSON 文件。
        路径为 BASE_DIR/memory。
        """

        self.AGENT_TOKENIZER_NAME: str = "Qwen/Qwen3-VL-8B-Instruct"
        """
        用于精确计算token数的分词器名称。
        默认使用 Qwen3-VL 的分词器。
        """

        self.AGENT_MODEL_PARAMS: Dict[str, Any] = {
            "model": "qwen3-vl",
            "temperature": 0.4,
            "max_tokens": 8192,
            "top_p": 0.4,
            "frequency_penalty": 1.2,
            "presence_penalty": 1.2,
        }
        """
        智能体模型调用参数配置。
        包含temperature、max_tokens等参数，可根据需求调整。
        """

        self.AGENT_TOOLS: List[Dict[str, Any]] = [
            {
                "name": "search_library",
                "description": "搜索故障库、漏报库、误报库，获取相关故障信息",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜索关键词"},
                        "limit": {
                            "type": "integer",
                            "description": "返回数量限制，默认5",
                        },
                        "library_type": {
                            "type": "string",
                            "description": "库类型，可选值：fault_library, missed_report_library, false_alarm_library, all",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "search_memory",
                "description": "搜索短期记忆和长期记忆",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜索关键词"},
                        "limit": {
                            "type": "integer",
                            "description": "返回数量限制，默认5",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "calculate",
                "description": "执行数学计算",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "数学表达式"}
                    },
                    "required": ["expression"],
                },
            },
            {
                "name": "compress_memory",
                "description": "对短期记忆进行压缩",
                "parameters": {"type": "object", "properties": {}},
            },
        ]
        """
        智能体可使用的工具列表。
        每个工具包含名称、描述和参数定义，用于动态生成系统提示词中的工具调用说明。
        """

        # ===== 智能体响应配置 =====
        self.AGENT_EMPTY_RESPONSE: str = "呃，Zero走神了@_@，请重新对我说。"
        """
        模型返回空内容时的默认提示语。
        当模型没有返回任何有效内容时，使用此文本作为兜底响应。
        """

        self.AGENT_TOOL_CALLING_MESSAGE: str = "正在调用工具..."
        """
        工具调用进行中的提示文本。
        当模型输出工具调用时，作为assistant消息的content内容。
        """

        self.AGENT_ERROR_RESPONSE: str = "抱歉，我暂时无法回答，请稍后再试。"
        """
        模型调用异常时的错误提示语。
        当模型调用发生异常或超时等错误时，使用此文本作为错误响应。
        """

        # ===== 智能体工具调用配置 =====
        self.AGENT_TOOL_CALL_TAG: str = "<tool_call>"
        """
        Qwen格式工具调用的开始标签。
        用于解析模型输出中的工具调用指令，默认值为"<tool_call>"。
        """

        self.AGENT_TOOL_CALL_END_TAG: str = "</tool_call>"
        """
        Qwen格式工具调用的结束标签。
        用于解析模型输出中的工具调用指令，默认值为"</tool_call>"。
        """

        # ===== 智能体记忆配置 =====
        self.AGENT_MEMORY_COMPRESS_RECENT_ROUNDS: int = 3
        """
        短期记忆压缩时保留的最近对话轮数。
        压缩时只对更早的历史对话做压缩总结，保留最近此轮数的完整原文。
        默认值为3轮。
        """

        self.AGENT_MEMORY_COMPRESS_MAX_TOKENS: int = 512
        """
        短期记忆压缩时生成摘要的最大token数。
        默认值为512。
        """

        self.AGENT_MEMORY_SEARCH_MAX_TOKENS: int = 100
        """
        短期记忆搜索时模型返回的最大token数。
        默认值为100。
        """
