#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASR语音识别服务模块

本模块实现了基于SenseVoiceSmall模型的语音识别HTTP服务，
支持将音频文件转换为文本。

服务架构：
    - 使用 Python 标准库的 http.server 模块构建 HTTP 服务
    - 使用 FunASR 框架加载和运行 SenseVoiceSmall 模型
    - 支持 multipart/form-data 格式的音频上传
    - 模型加载到内存后常驻，避免重复加载开销

主要特点：
    - 中文语音识别：支持普通话语音转文字
    - 自动端点检测：内置VAD自动切分，适配长音频
    - 文本归一化：自动添加标点符号
    - 常驻服务：模型启动时加载一次，常驻显存

接口说明：
    POST /api/asr/transcribe
        - 请求格式：multipart/form-data
        - 参数：
            - audio: 音频文件（支持wav, mp3, webm等格式）
            - language: 语言类型（默认zh，可选auto/en/yue/ja/ko）
            - use_itn: 是否开启文本归一化（默认true）
        - 响应格式：JSON
            - success: 是否成功
            - text: 识别的文本内容
            - duration: 音频时长（秒）
            - language: 使用的语言类型

    GET /health
        - 健康检查接口
        - 返回服务状态、设备信息、模型信息等
"""

import os
import json
import io
import sys
import re
import time
import subprocess
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
from email.parser import BytesParser
from email.policy import default


class ASRService:
    """ASR语音识别服务类

    封装了SenseVoiceSmall模型的加载和推理逻辑，提供统一的语音识别接口。
    SenseVoiceSmall是阿里达摩院开源的轻量级语音识别模型，
    支持多种语言的语音转文字，延迟极低。

    属性：
        config: 系统配置对象
        logger: 日志记录器对象
        model: FunASR模型实例（延迟加载）
        device: 运行设备（"cuda" 或 "cpu"）
        model_dir: 模型文件目录路径
        host: 服务监听地址
        port: 服务监听端口
        language: 默认识别语言
        use_itn: 是否开启文本归一化
    """

    def __init__(self, config=None, logger=None):
        """初始化ASR服务

        Args:
            config: 配置对象，需包含以下属性：
                - ASR_MODEL_DIR: 模型文件目录
                - ASR_HOST: 服务监听地址
                - ASR_PORT: 服务监听端口
            logger: 日志对象
        """
        self.config = config
        self.logger = logger
        self.model = None
        self.device = "cpu"

        if config:
            self.model_dir = config.ASR_MODEL_DIR
            self.host = config.ASR_HOST
            self.port = config.ASR_PORT
        else:
            self.model_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models", "SenseVoiceSmall"
            )
            self.host = "0.0.0.0"
            self.port = 8002

        self.language = "zh"
        self.use_itn = True

    def load_model(self):
        """加载SenseVoiceSmall模型

        从本地目录加载模型权重。模型加载是一个耗时操作，
        通常在服务启动时调用一次，加载完成后模型常驻内存。

        Returns:
            bool: 模型是否加载成功
        """
        if self.logger:
            self.logger.info(f"[系统] 正在加载ASR模型: {self.model_dir}")
        else:
            print(f"[系统] 正在加载ASR模型: {self.model_dir}")

        try:
            import torchaudio
        except ImportError:
            error_msg = "缺少torchaudio依赖，请安装: pip install torchaudio"
            if self.logger:
                self.logger.error(f"[错误] {error_msg}")
            else:
                print(f"[错误] {error_msg}")
            return False

        try:
            from funasr import AutoModel
            os.makedirs(self.model_dir, exist_ok=True)
            if os.path.exists(os.path.join(self.model_dir, "model.pt")):
                model_path = self.model_dir
            else:
                model_path = "iic/SenseVoiceSmall"
            self.model = AutoModel(
                model=model_path,
                trust_remote_code=True,
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                device=self.device,
            )
            if self.logger:
                self.logger.info(f"[系统] ASR模型加载成功，设备: {self.device}")
            else:
                print(f"[系统] ASR模型加载成功，设备: {self.device}")
            return True
        except Exception as e:
            if self.logger:
                self.logger.error(f"[错误] ASR模型加载失败: {str(e)}")
            else:
                print(f"[错误] ASR模型加载失败: {str(e)}")
            return False

    def transcribe(self, audio_bytes, language=None, use_itn=None):
        """将音频字节转换为文本

        Args:
            audio_bytes: 音频文件的字节数据
            language: 语言类型（默认使用服务默认值）
            use_itn: 是否开启文本归一化（默认使用服务默认值）

        Returns:
            dict: 识别结果字典，包含：
                - success: 是否成功
                - text: 识别的文本内容
                - duration: 音频时长
                - language: 使用的语言类型
        """
        if self.model is None:
            if not self.load_model():
                return {"success": False, "error": "模型未加载"}

        lang = language or self.language
        itn = use_itn if use_itn is not None else self.use_itn

        try:
            audio_buffer = io.BytesIO(audio_bytes)
            res = self.model.generate(
                input=audio_buffer,
                cache={},
                language=lang,
                use_itn=itn,
                batch_size_s=60,
            )

            if not res or len(res) == 0:
                return {"success": True, "text": "", "duration": 0, "language": lang}

            from funasr.utils.postprocess_utils import rich_transcription_postprocess
            text = rich_transcription_postprocess(res[0]["text"])
            duration = res[0].get("duration", 0)

            return {
                "success": True,
                "text": text,
                "duration": duration,
                "language": lang
            }
        except Exception as e:
            if self.logger:
                self.logger.error(f"[错误] ASR推理失败: {str(e)}")
            else:
                print(f"[错误] ASR推理失败: {str(e)}")
            return {"success": False, "error": str(e)}


class ASRRequestHandler(BaseHTTPRequestHandler):
    """ASR HTTP请求处理器类

    继承自BaseHTTPRequestHandler，实现了HTTP服务的请求处理逻辑。
    支持健康检查和语音识别两个接口。

    类变量说明：
        model: FunASR模型实例（全局共享）
        device: 运行设备（cpu）
        model_dir: 模型文件目录
        host: 监听地址
        port: 监听端口
        language: 默认识别语言
        use_itn: 是否开启文本归一化

    接口列表：
        GET /health - 健康检查
        POST /api/asr/transcribe - 语音转文字
        OPTIONS * - CORS预检请求
    """

    model = None
    device = "cpu"
    model_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models", "SenseVoiceSmall"
    )
    host = "0.0.0.0"
    port = 8002
    language = "zh"
    use_itn = True

    def _send_json(self, data, status_code=200):
        """发送JSON格式的HTTP响应

        Args:
            data: 要发送的数据（字典或列表）
            status_code: HTTP状态码，默认200
        """
        response_body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response_body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(response_body)

    def do_OPTIONS(self):
        """处理OPTIONS请求（CORS预检请求）"""
        self._send_json({"status": "ok"})

    def do_GET(self):
        """处理GET请求

        当前仅支持/health健康检查接口。
        """
        parsed_path = urlparse(self.path).path
        if parsed_path == "/health":
            self._send_json({
                "success": True,
                "status": "running" if self.model else "unavailable",
                "model": "SenseVoiceSmall",
                "device": self.device,
                "loaded": self.model is not None
            })
        else:
            self._send_json({"success": False, "message": "接口不存在"}, 404)

    def do_POST(self):
        """处理POST请求（语音识别接口）

        接收multipart/form-data格式的请求，包含音频文件和识别参数。

        请求参数（form-data）：
            - audio: 音频文件（支持wav, mp3, webm等格式）
            - language: 语言类型（可选，默认zh）
            - use_itn: 是否开启文本归一化（可选，默认true）
        """
        parsed_path = urlparse(self.path).path
        if parsed_path != "/api/asr/transcribe":
            print(f"[ASR] [请求] 接口不存在: {parsed_path}")
            self._send_json({"success": False, "message": "接口不存在"}, 404)
            return

        try:
            content_type = self.headers.get("Content-Type", "")
            print(f"[ASR] [请求] 接收到POST请求，Content-Type: {content_type[:50]}...")
            
            if "multipart/form-data" not in content_type:
                print(f"[ASR] [错误] 请求格式错误，不支持的Content-Type: {content_type}")
                self._send_json(
                    {"success": False, "message": "仅支持multipart/form-data格式"},
                    400,
                )
                return

            content_length = int(self.headers.get("Content-Length", 0))
            print(f"[ASR] [处理] 请求体大小: {content_length} bytes")
            
            body = self.rfile.read(content_length)
            print(f"[ASR] [处理] 已读取请求体: {len(body)} bytes")

            msg = BytesParser(policy=default).parsebytes(
                b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
            )

            language = self.language
            use_itn = self.use_itn
            audio_content = None
            filename = "unknown"
            content_type_header = ""

            if msg.is_multipart():
                print(f"[ASR] [解析] 开始解析multipart数据")
                for part in msg.walk():
                    content_disposition = part.get("Content-Disposition", "")
                    if "form-data" in content_disposition:
                        match = re.search(r'name="([^"]+)"', content_disposition)
                        if match:
                            name = match.group(1)
                            if name == "language":
                                language = part.get_content()
                                print(f"[ASR] [解析] 语言参数: {language}")
                            elif name == "use_itn":
                                use_itn = part.get_content().lower() == "true"
                                print(f"[ASR] [解析] 文本归一化: {use_itn}")
                            elif name == "audio":
                                filename_match = re.search(r'filename="([^"]+)"', content_disposition)
                                if filename_match:
                                    filename = filename_match.group(1)
                                content_type_header = part.get("Content-Type", "")
                                audio_content = part.get_content()
                                print(f"[ASR] [解析] 音频文件: {filename}, Content-Type: {content_type_header}")

            if audio_content is None:
                print(f"[ASR] [错误] 未找到音频文件数据")
                self._send_json({"success": False, "message": "未上传音频文件"}, 400)
                return

            if isinstance(audio_content, str):
                print(f"[ASR] [处理] 音频内容为字符串，进行编码转换")
                audio_content = audio_content.encode("latin-1")
            
            print(f"[ASR] [处理] 音频数据大小: {len(audio_content)} bytes")

            if self.model is None:
                print(f"[ASR] [错误] ASR模型未加载")
                self._send_json({"success": False, "message": "ASR模型未加载"}, 503)
                return

            print(f"[ASR] [推理] 开始语音识别")
            print(f"[ASR] [推理] 参数: language={language}, use_itn={use_itn}")
            print(f"[ASR] [推理] 音频文件名: {filename}")

            audio_content = self._convert_audio_to_wav(audio_content, filename)
            print(f"[ASR] [推理] 处理后音频大小: {len(audio_content)} bytes")

            from funasr.utils.postprocess_utils import rich_transcription_postprocess

            audio_buffer = io.BytesIO(audio_content)
            start_time = time.time()
            res = self.model.generate(
                input=audio_buffer,
                cache={},
                language=language,
                use_itn=use_itn,
                batch_size_s=60,
            )
            end_time = time.time()
            
            print(f"[ASR] [推理] 模型推理完成，耗时: {(end_time - start_time):.2f}秒")

            if not res or len(res) == 0:
                print(f"[ASR] [结果] 模型返回空结果")
                result = {
                    "success": True,
                    "text": "",
                    "duration": 0,
                    "language": language
                }
            else:
                print(f"[ASR] [结果] 模型返回结果: {res}")
                text = rich_transcription_postprocess(res[0]["text"])
                duration = res[0].get("duration", 0)
                print(f"[ASR] [结果] 识别文本: '{text}'")
                print(f"[ASR] [结果] 音频时长: {duration}秒")
                result = {
                    "success": True,
                    "text": text,
                    "duration": duration,
                    "language": language
                }

            print(f"[ASR] [响应] 返回识别结果，耗时: {(time.time() - start_time):.2f}秒")
            self._send_json(result)

        except Exception as e:
            print(f"[ASR] [错误] 识别失败: {str(e)}")
            import traceback
            print(f"[ASR] [错误] 异常堆栈:\n{traceback.format_exc()}")
            self._send_json(
                {"success": False, "message": "语音识别失败", "error": str(e)}, 500
            )

    def log_message(self, format, *args):
        """禁用默认的日志输出"""
        return
    
    def _convert_audio_to_wav(self, audio_bytes, filename):
        """将非wav格式的音频转换为wav格式
        
        Args:
            audio_bytes: 原始音频字节数据
            filename: 原始文件名（用于判断格式）
            
        Returns:
            bytes: 转换后的wav格式音频字节，如果转换失败则返回原始数据
        """
        ext = os.path.splitext(filename)[1].lower()
        
        if ext in ('.wav', '.wave'):
            print(f"[ASR] [转换] 文件已是wav格式，无需转换")
            return audio_bytes
        
        print(f"[ASR] [转换] 需要将{ext}格式转换为wav格式")
        
        try:
            import tempfile
            
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as input_file:
                input_file.write(audio_bytes)
                input_path = input_file.name
            
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as output_file:
                output_path = output_file.name
            
            cmd = [
                'ffmpeg',
                '-y',
                '-i', input_path,
                '-acodec', 'pcm_s16le',
                '-ac', '1',
                '-ar', '16000',
                output_path
            ]
            
            print(f"[ASR] [转换] 执行命令: {' '.join(cmd)}")
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                print(f"[ASR] [转换] ffmpeg转换失败: {result.stderr}")
                os.unlink(input_path)
                os.unlink(output_path)
                return audio_bytes
            
            with open(output_path, 'rb') as f:
                wav_bytes = f.read()
            
            os.unlink(input_path)
            os.unlink(output_path)
            
            print(f"[ASR] [转换] 转换成功，原始大小: {len(audio_bytes)} bytes, 转换后大小: {len(wav_bytes)} bytes")
            return wav_bytes
            
        except Exception as e:
            print(f"[ASR] [转换] 转换异常: {str(e)}")
            return audio_bytes


def run_server(model_dir=None, host="0.0.0.0", port=8002):
    """启动ASR HTTP服务

    这是服务的入口函数，负责：
    1. 配置服务参数（模型目录、监听地址、端口）
    2. 加载SenseVoiceSmall模型
    3. 启动HTTP服务器并开始监听请求

    Args:
        model_dir: 模型文件目录，不指定则使用默认路径
        host: 监听地址，默认"0.0.0.0"
        port: 监听端口，默认8002
    """
    if model_dir:
        ASRRequestHandler.model_dir = model_dir
    ASRRequestHandler.host = host
    ASRRequestHandler.port = port

    print(f"[系统] 正在加载ASR模型: {ASRRequestHandler.model_dir}")
    try:
        from funasr import AutoModel
        os.makedirs(ASRRequestHandler.model_dir, exist_ok=True)
        if os.path.exists(os.path.join(ASRRequestHandler.model_dir, "model.pt")):
            model_path = ASRRequestHandler.model_dir
        else:
            model_path = "iic/SenseVoiceSmall"
        ASRRequestHandler.model = AutoModel(
            model=model_path,
            trust_remote_code=True,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device=ASRRequestHandler.device,
        )
        print(f"[系统] ASR模型加载成功，设备: {ASRRequestHandler.device}")
    except Exception as e:
        print(f"[错误] ASR模型加载失败: {str(e)}")
        sys.exit(1)

    server = HTTPServer((host, port), ASRRequestHandler)
    print(f"[系统] ASR语音识别服务已启动")
    print(f"[系统] 监听地址: http://{host}:{port}")
    print(f"[系统] 识别接口: POST http://127.0.0.1:{port}/api/asr/transcribe")
    print(f"[系统] 健康检查: GET  http://127.0.0.1:{port}/health")
    print("-" * 60)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[系统] 服务关闭")
        server.server_close()


if __name__ == "__main__":
    """命令行入口

    支持通过命令行参数配置服务：
        --model_dir: 模型目录
        --host: 监听地址
        --port: 监听端口
    """
    import argparse
    parser = argparse.ArgumentParser(description="ASR Voice Recognition Service")
    parser.add_argument("--model_dir", type=str, default=None, help="模型目录")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8002, help="监听端口")
    args = parser.parse_args()

    run_server(model_dir=args.model_dir, host=args.host, port=args.port)
