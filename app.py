#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
零样本故障检测系统 - Flask后端主入口

功能概述：
- 系统启动入口，负责应用初始化和路由注册
- 自动检测并启动Qwen-VL和Grounding DINO相关服务
- 注册所有API接口和页面路由
- 管理Flask应用的生命周期
"""

import os
import subprocess
import requests
import time
from flask import Flask, render_template, request, send_from_directory, Request
from flask_cors import CORS

from config import get_config
from utils import LoggerHelper, FileHelper
from storage import RecordStore, DatabaseManager
from api import DetectAPI, ChatAPI, ResultAPI, ReviewAPI


# 自定义请求类，支持大批量文件上传
class BatchUploadRequest(Request):
    """自定义请求类，支持大批量文件上传

    继承Flask的Request类，扩展表单上传的大小限制，
    以支持单批次上传大量图片文件的场景。

    属性说明：
    - max_form_parts: 最大表单部件数量（支持十万级单图上传）
    - max_form_memory_size: 内存中缓存的最大表单数据大小
    """

    max_form_parts = 0
    max_form_memory_size = 0

    @classmethod
    def init_from_config(cls, config):
        """从配置对象初始化请求类参数

        Args:
            config: 配置对象，需包含 MAX_FORM_PARTS 和 MAX_FORM_MEMORY_SIZE
        """
        cls.max_form_parts = config.MAX_FORM_PARTS
        cls.max_form_memory_size = config.MAX_FORM_MEMORY_SIZE


# 检查指定HTTP服务是否可用
def check_service(
    host: str, port: int, timeout: int = 3, endpoint: str = "/health"
) -> bool:
    """检查HTTP服务是否可用

    通过发送HTTP GET请求检测指定服务的健康状态。

    Args:
        host: 服务主机地址
        port: 服务端口号
        timeout: 请求超时时间（秒）
        endpoint: 健康检查端点路径

    Returns:
        bool: 服务可用返回True，否则返回False
    """
    try:
        response = requests.get(f"http://{host}:{port}{endpoint}", timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


# 启动Qwen-VL多模态大模型服务
def start_qwen_vl_service(config, logger):
    """启动Qwen-VL多模态大模型服务

    检查Qwen-VL服务是否已启动，如果未启动则尝试通过启动脚本启动，
    并循环等待服务就绪。Qwen-VL服务使用vLLM部署，提供OpenAI兼容接口。

    Args:
        config: 配置对象，包含Qwen-VL相关配置
        logger: 日志记录器

    Returns:
        bool: 服务启动成功返回True，失败返回False
    """
    logger.info(
        f"检查Qwen-VL服务状态: http://{config.QWEN_VL_HOST}:{config.QWEN_VL_PORT}"
    )

    # 先检查服务是否已在运行
    if check_service(config.QWEN_VL_HOST, config.QWEN_VL_PORT, endpoint="/v1/models"):
        logger.info("Qwen-VL服务已启动")
        return True

    logger.info("Qwen-VL服务未启动，尝试启动...")
    try:
        # Qwen-VL服务启动脚本路径
        script_path = os.path.join(config.BASE_DIR, "scripts", "start_qwenvl_vllm.sh")
        if os.path.exists(script_path):
            # 使用subprocess后台启动服务
            subprocess.Popen(
                ["bash", script_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            logger.info(f"已启动Qwen-VL服务脚本: {script_path}")

            # 循环等待服务启动，最多等待150次（300秒）
            for i in range(150):
                time.sleep(2)

                if check_service(
                    config.QWEN_VL_HOST, config.QWEN_VL_PORT, endpoint="/v1/models"
                ):
                    logger.info("Qwen-VL服务启动成功")
                    return True
                logger.info(f"等待Qwen-VL服务启动... ({i+1}/150)")

            logger.warning("Qwen-VL服务启动超时，继续启动主程序")
            return False
        else:
            logger.warning(f"Qwen-VL启动脚本不存在: {script_path}")
            return False
    except Exception as e:
        logger.error(f"启动Qwen-VL服务失败: {e}")
        return False


def start_grounding_dino_service(config, logger):
    """启动Grounding DINO目标检测服务

    检查Grounding DINO服务是否已启动，如果未启动则尝试启动Python服务，
    并循环等待服务就绪。Grounding DINO用于零样本目标检测。

    Args:
        config: 配置对象，包含Grounding DINO相关配置
        logger: 日志记录器

    Returns:
        bool: 服务启动成功返回True，失败返回False
    """
    logger.info(
        f"检查Grounding DINO服务状态: http://{config.GROUNDING_DINO_HOST}:{config.GROUNDING_DINO_PORT}"
    )

    # 先检查服务是否已在运行
    if check_service(config.GROUNDING_DINO_HOST, config.GROUNDING_DINO_PORT):
        logger.info("Grounding DINO服务已启动")
        return True

    logger.info("Grounding DINO服务未启动，尝试启动...")
    try:
        # Grounding DINO服务脚本路径
        service_path = os.path.join(
            config.BASE_DIR, "service", "groundingdino_service.py"
        )
        if os.path.exists(service_path):
            # 使用subprocess后台启动服务，传递配置参数
            subprocess.Popen(
                [
                    "python",
                    service_path,
                    "--model_dir",
                    config.GROUNDING_DINO_MODEL_DIR,
                    "--host",
                    config.GROUNDING_DINO_HOST,
                    "--port",
                    str(config.GROUNDING_DINO_PORT),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            logger.info(f"已启动Grounding DINO服务: {service_path}")

            # 循环等待服务启动，最多等待150次（300秒）
            for i in range(150):
                time.sleep(2)

                if check_service(
                    config.GROUNDING_DINO_HOST, config.GROUNDING_DINO_PORT
                ):
                    logger.info("Grounding DINO服务启动成功")
                    return True
                logger.info(f"等待Grounding DINO服务启动... ({i+1}/150)")

            logger.warning("Grounding DINO服务启动超时，继续启动主程序")
            return False
        else:
            logger.warning(f"Grounding DINO服务文件不存在: {service_path}")
            return False
    except Exception as e:
        logger.error(f"启动Grounding DINO服务失败: {e}")
        return False


def start_asr_service(config, logger):
    """启动ASR语音识别服务

    检查ASR服务是否已启动，如果未启动则尝试启动Python服务，
    并循环等待服务就绪。ASR服务用于语音转文字功能。

    Args:
        config: 配置对象，包含ASR相关配置
        logger: 日志记录器

    Returns:
        bool: 服务启动成功返回True，失败返回False
    """
    logger.info(f"检查ASR服务状态: http://{config.ASR_HOST}:{config.ASR_PORT}")

    # 先检查服务是否已在运行
    if check_service(config.ASR_HOST, config.ASR_PORT):
        logger.info("ASR服务已启动")
        return True

    logger.info("ASR服务未启动，尝试启动...")
    try:
        # ASR服务脚本路径
        service_path = os.path.join(config.BASE_DIR, "service", "asr_service.py")
        if os.path.exists(service_path):
            # 使用subprocess后台启动服务，传递配置参数
            subprocess.Popen(
                [
                    "python",
                    service_path,
                    "--model_dir",
                    config.ASR_MODEL_DIR,
                    "--host",
                    config.ASR_HOST,
                    "--port",
                    str(config.ASR_PORT),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            logger.info(f"已启动ASR服务: {service_path}")

            # 循环等待服务启动，最多等待150次（300秒）
            for i in range(150):
                time.sleep(2)

                if check_service(config.ASR_HOST, config.ASR_PORT):
                    logger.info("ASR服务启动成功")
                    return True
                logger.info(f"等待ASR服务启动... ({i+1}/150)")

            logger.warning("ASR服务启动超时，继续启动主程序")
            return False
        else:
            logger.warning(f"ASR服务文件不存在: {service_path}")
            return False
    except Exception as e:
        logger.error(f"启动ASR服务失败: {e}")
        return False


# 注册应用路由
def _register_routes(app, detect_api, chat_api, result_api, review_api, config):
    """注册应用路由

    将所有页面路由和API路由注册到Flask应用中。

    Args:
        app: Flask应用实例
        detect_api: 普通模式：故障检测API实例
        chat_api: 智能体模式：对话API实例
        result_api: 普通模式：故障检测结果展示API实例
        review_api: 普通模式：故障检测结果复核API实例
        config: 配置对象
    """

    ########################################################
    # 辅助路由
    ########################################################
    # 首页
    @app.route("/")
    def index():
        """首页路由 - 渲染检测入口页面"""
        return render_template("index.html")

    # 访问上传的文件
    @app.route("/uploads/<path:filename>")
    def serve_uploads(filename):
        """上传文件访问路由 - 提供上传文件的静态访问

        Args:
            filename: 文件相对路径
        """
        return send_from_directory(config.UPLOADS_DIR, filename)

    # 智能体模式对话页面
    @app.route("/agent")
    def agent_page():
        """智能体模式页面路由 - 渲染智能体对话页面（待开发）"""
        return render_template("agent.html")

    ########################################################
    # 普通模式
    ########################################################
    # 普通模式-检测结果展示
    @app.route("/results")
    def results():
        """检测结果页面路由 - 渲染检测结果列表页

        从内存存储中获取指定时间戳的检测结果，
        并将图片路径设置为原图路径供前端展示。
        """
        timestamp = request.args.get("timestamp", "")
        result_data = result_api.storage.get(timestamp, [])

        # 统一设置图片路径为原图路径（results页面缩略图显示原图）
        for result in result_data:
            result["fileName"] = result.get("filename", "")
            result["imagePath"] = (
                f"/uploads/{timestamp}/aim_detect/{result['fileName']}"
            )

        return render_template("results.html", results=result_data, timestamp=timestamp)

    # 普通模式-检测结果详情
    @app.route("/detail/<string:timestamp>/<int:result_id>")
    def detail(timestamp, result_id):
        """检测详情页面路由 - 渲染单张图片的检测详情页

        支持用户在图像上手动画框标记，以及人工复核操作。

        Args:
            timestamp: 检测批次时间戳
            result_id: 结果ID
        """
        result_list = result_api.storage.get(timestamp, [])
        detail_data = next(
            (item for item in result_list if item["id"] == result_id), None
        )

        if not detail_data:
            # 未找到检测结果时的默认数据
            result_api.logger.warning(
                f"未找到检测记录：timestamp={timestamp}, id={result_id}, 总记录数={len(result_list)}"
            )
            from datetime import datetime

            detail_data = {
                "id": result_id,
                "fileName": "未知文件",
                "status": "未知",
                "confidence": 0.0,
                "description": "未找到对应检测结果",
                "detectTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "imagePath": "",
                "bboxes": [],
                "method": "",
            }
        else:
            from datetime import datetime

            detail_data["detectTime"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            detail_data["bboxes"] = detail_data.get("bboxes", [])
            detail_data["method"] = detail_data.get("method", "")
            # 详情页也显示原图，用户可手动画框
            detail_data["imagePath"] = (
                f"/uploads/{timestamp}/aim_detect/{detail_data['fileName']}"
            )

        return render_template("detail.html", result=detail_data, timestamp=timestamp)

    # 普通模式-系统库管理页面
    @app.route("/library")
    def library_page():
        """库管理页面路由 - 渲染故障库/漏报库/误报库管理页面"""
        return render_template("library.html")

    # 普通模式-故障检测
    @app.route("/api/detect", methods=["POST"])
    def detect():
        """检测API接口 - 执行故障检测

        接收上传的图片文件和检测参数，调用检测服务执行检测，
        保存检测结果到数据库和内存存储。
        """
        return detect_api.detect()

    # 普通模式-检测结果确认入库
    @app.route("/api/review/confirm", methods=["POST"])
    def review_confirm():
        """确认入库API接口 - 将检测结果确认为故障并入库"""
        return review_api.confirm_fault()

    # 普通模式-检测结果批量确认入库
    @app.route("/api/review/batch-confirm", methods=["POST"])
    def review_batch_confirm():
        """批量确认入库API接口 - 将当前页的异常结果批量确认为故障并入库"""
        return review_api.batch_confirm_fault()

    # 普通模式-检测结果漏报入库
    @app.route("/api/review/missed", methods=["POST"])
    def review_missed():
        """漏报入库API接口 - 标记为漏报并加入漏报库和故障库"""
        return review_api.missed_report()

    # 普通模式-检测结果误报入库
    @app.route("/api/review/false", methods=["POST"])
    def review_false():
        """误报入库API接口 - 标记为误报并加入误报库"""
        return review_api.false_alarm()

    # 普通模式-系统库数据查询
    @app.route("/api/library", methods=["GET"])
    def get_library():
        """库数据查询API接口 - 获取指定类型的库数据"""
        return review_api.get_library_data()

    # 普通模式-获取故障检测时前端显示的等待内容
    @app.route("/api/waiting-content", methods=["GET"])
    def waiting_content():
        """等待内容API接口 - 获取检测等待时展示的内容（笑话/典故等）"""
        return detect_api.get_waiting_content()

    ########################################################
    # 智能体模式
    ########################################################
    # 智能体模式-对话
    @app.route("/api/chat", methods=["POST"])
    def chat():
        """智能体对话API接口 - 处理智能体对话请求"""
        return chat_api.chat()

    # 智能体模式-获取Token使用情况
    @app.route("/api/chat/token-usage", methods=["GET"])
    def chat_token_usage():
        """获取Token使用情况API接口"""
        return chat_api.get_token_usage()

    # 智能体模式-手动压缩短期记忆
    @app.route("/api/chat/compress", methods=["POST"])
    def chat_compress():
        """手动压缩短期记忆API接口"""
        return chat_api.compress_memory()

    # 智能体模式-用户反馈
    @app.route("/api/chat/feedback", methods=["POST"])
    def chat_feedback():
        """用户反馈API接口 - 记录用户对智能体回复的反馈"""
        return chat_api.feedback()

    # 智能体模式-获取模型信息
    @app.route("/api/chat/model-info", methods=["GET"])
    def chat_model_info():
        """获取模型信息API接口 - 返回模型最大上下文窗口大小"""
        return chat_api.get_model_info()

    # 智能体模式-获取会话列表或创建新对话
    @app.route("/api/chat/conversations", methods=["GET", "POST"])
    def chat_conversations():
        """获取会话列表或创建新对话API接口"""
        if request.method == "GET":
            return chat_api.get_conversations()
        else:
            return chat_api.create_conversation()

    # 智能体模式-获取会话历史记录或删除对话
    @app.route("/api/chat/conversations/<string:session_id>", methods=["GET", "DELETE"])
    def chat_conversation(session_id):
        """获取会话历史记录或删除对话API接口"""
        if request.method == "GET":
            return chat_api.get_conversation_history(session_id)
        else:
            return chat_api.delete_conversation(session_id)

    # 智能体模式-结束会话
    @app.route("/api/chat/conversations/<string:session_id>/end", methods=["POST"])
    def chat_end_session(session_id):
        """结束会话API接口"""
        return chat_api.end_session(session_id)

    # 智能体模式-获取完整会话历史记录
    @app.route("/api/chat/conversations/<string:session_id>/full", methods=["GET"])
    def chat_full_conversation_history(session_id):
        """获取完整会话历史记录API接口"""
        return chat_api.get_full_conversation_history(session_id)

    # 智能体模式-更新会话标题
    @app.route("/api/chat/conversations/<string:session_id>/title", methods=["PUT"])
    def chat_update_title(session_id):
        """更新会话标题API接口"""
        return chat_api.update_conversation_title(session_id)

    # 智能体模式-打开指定标题的对话
    @app.route("/api/chat/conversations/open", methods=["POST"])
    def chat_open_conversation():
        """打开指定标题的对话API接口"""
        return chat_api.open_conversation()

    # 智能体模式-获取或记录上次退出时的会话
    @app.route("/api/chat/last-conversation", methods=["GET", "POST"])
    def chat_last_conversation():
        """获取或记录上次退出时的会话API接口"""
        if request.method == "GET":
            return chat_api.get_last_conversation()
        else:
            return chat_api.record_last_conversation()

    # 智能体模式-获取智能体记忆内容
    @app.route("/api/chat/memory", methods=["GET"])
    def chat_memory():
        """获取智能体记忆内容API接口"""
        return chat_api.get_memory()

    # 智能体模式-语音转文字
    @app.route("/api/speech-to-text", methods=["POST"])
    def speech_to_text():
        """语音转文字API接口 - 将音频文件转换为文本"""
        return chat_api.speech_to_text()


def create_app(env: str = "default"):
    """创建Flask应用实例

    应用工厂函数，负责：
    1. 加载配置
    2. 初始化日志
    3. 启动依赖服务（Qwen-VL、Grounding DINO）
    4. 初始化存储和API实例
    5. 注册所有路由

    Args:
        env: 运行环境名称（development/production/default）

    Returns:
        Flask: 配置好的Flask应用实例
    """
    # 加载配置
    config = get_config(env)

    # 自定义请求类 支持大规模批量上传文件
    BatchUploadRequest.init_from_config(config)

    # 创建Flask应用
    app = Flask(__name__)
    app.request_class = BatchUploadRequest
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    CORS(app)  # 启用跨域支持

    # 确保文件上传目录存在
    FileHelper.ensure_dir(config.UPLOADS_DIR)

    # 初始化日志系统
    logger = LoggerHelper.setup_logger(
        name="app",
        log_dir=config.LOGS_DIR,
        level=config.LOG_LEVEL,
        format_str=config.LOG_FORMAT,
        date_format=config.LOG_DATE_FORMAT,
    )

    # 启动相关依赖服务
    logger.info("=== 启动相关服务 ===")
    # qwen-vl 服务
    qwen_vl_ready = start_qwen_vl_service(config, logger)
    if not qwen_vl_ready:
        logger.error("Qwen-VL服务启动失败，无法启动主程序，退出系统")
        raise SystemExit("Qwen-VL服务启动失败，系统退出")
    # grounding-dino 服务
    grounding_dino_ready = start_grounding_dino_service(config, logger)
    if not grounding_dino_ready:
        logger.error("Grounding DINO服务启动失败，无法启动主程序，退出系统")
        raise SystemExit("Grounding DINO服务启动失败，系统退出")
    # asr 服务
    asr_ready = start_asr_service(config, logger)
    if not asr_ready:
        logger.error("ASR服务启动失败，无法启动主程序，退出系统")
        raise SystemExit("ASR服务启动失败，系统退出")
    logger.info("=== 所有服务启动成功 ===")

    # 初始化存储层
    storage = RecordStore()

    # 初始化各API业务类
    # 普通模式
    detect_api = DetectAPI(config, logger, storage)  # 故障检测
    result_api = ResultAPI(config, logger, storage)  # 检测结果展示
    review_api = ReviewAPI(config, logger)  # 检测结果审核入库
    # 智能体模式
    chat_api = ChatAPI(config, logger)  # 智能体对话

    # 注册所有路由
    _register_routes(app, detect_api, chat_api, result_api, review_api, config)

    logger.info(f"应用初始化完成，环境: {env}")

    return app


if __name__ == "__main__":
    """主程序入口

    启动Flask服务器，监听配置中指定的地址和端口。
    生产环境建议使用Gunicorn或uWSGI部署。
    """
    # 加载系统配置
    config = get_config("default")
    # 创建Flask应用实例
    app = create_app("default")
    # 启动Flask服务器
    app.run(
        debug=config.DEBUG,
        host=config.HOST,
        port=config.PORT,
        use_reloader=False,
    )
