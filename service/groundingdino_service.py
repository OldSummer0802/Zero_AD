#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grounding DINO 批量推理常驻服务模块

本模块实现了 Grounding DINO 零样本目标检测模型的 HTTP 服务，
支持单张和批量图片的目标检测。

服务架构：
    - 使用 Python 标准库的 http.server 模块构建 HTTP 服务
    - 使用 Transformers 库加载和运行 Grounding DINO 模型
    - 支持 multipart/form-data 格式的图片上传
    - 一次前向推理完成批量图片的检测

主要特点：
    - 零样本目标检测：根据文本描述检测任意物体，无需训练
    - 批量处理：支持一次上传多张图片，批量推理提高效率
    - 常驻服务：模型加载到内存后常驻，避免重复加载开销
    - 轻量级依赖：仅需 pytorch + transformers + pillow

接口说明：
    POST /api/detect
        - 请求格式：multipart/form-data
        - 参数：
            - image: 图片文件（可多个，支持批量）
            - prompt: 检测提示词（英文，多个目标用 ". " 分隔）
            - threshold: 置信度阈值（可选，默认0.3）
        - 响应格式：JSON
            - success: 是否成功
            - batch_size: 批量大小
            - threshold: 使用的阈值
            - prompt: 使用的提示词
            - results: 检测结果列表

    GET /health
        - 健康检查接口
        - 返回服务状态、设备信息、模型信息等
"""

import os
import json
import io
import sys
import re
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
from email.parser import BytesParser
from email.policy import default

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


class GroundingDinoService:
    """Grounding DINO 目标检测服务类

    封装了 Grounding DINO 模型的加载和推理逻辑，提供统一的检测接口。
    Grounding DINO 是一种开放词汇（open-vocabulary）目标检测模型，
    可以根据任意文本描述检测图片中的物体，无需针对特定类别训练。

    使用场景：
        - 工业缺陷检测：根据缺陷描述检测产品表面缺陷
        - 通用目标检测：根据文本描述检测任意物体
        - 批量处理：一次处理多张图片，提高检测效率

    属性：
        config: 系统配置对象
        logger: 日志记录器对象
        processor: 图像处理器（AutoProcessor 实例）
        model: Grounding DINO 模型实例
        device: 运行设备（"cuda" 或 "cpu"）
        model_dir: 模型文件目录路径
        host: 服务监听地址
        port: 服务监听端口
        threshold: 默认检测置信度阈值
        max_batch_size: 最大批量处理图片数量
    """
    
    def __init__(self, config=None, logger=None):
        """初始化 Grounding DINO 服务

        Args:
            config: 配置对象，需包含以下属性：
                - GROUNDING_DINO_MODEL_DIR: 模型文件目录
                - GROUNDING_DINO_HOST: 服务监听地址
                - GROUNDING_DINO_PORT: 服务监听端口
                - GROUNDING_DINO_THRESHOLD: 默认置信度阈值
            logger: 日志对象
        """
        self.config = config
        self.logger = logger
        # 模型处理器和模型实例（延迟加载）
        self.processor = None
        self.model = None
        # 自动选择运行设备，优先使用 GPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if config:
            # 从配置中读取参数
            self.model_dir = config.GROUNDING_DINO_MODEL_DIR
            self.host = config.GROUNDING_DINO_HOST
            self.port = config.GROUNDING_DINO_PORT
            self.threshold = config.GROUNDING_DINO_THRESHOLD
        else:
            # 使用默认配置
            self.model_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models", "grounding-dino-tiny"
            )
            self.host = "0.0.0.0"
            self.port = 8001
            self.threshold = 0.3
        
        # 最大批量处理大小，防止内存溢出
        self.max_batch_size = 16
    
    def load_model(self):
        """加载 Grounding DINO 模型

        从本地目录加载模型权重和处理器。模型加载是一个耗时操作，
        通常在服务启动时调用一次，加载完成后模型常驻内存。

        Returns:
            bool: 模型是否加载成功
        """
        if self.logger:
            self.logger.info(f"[系统] 正在加载 Grounding DINO 模型: {self.model_dir}")
        else:
            print(f"[系统] 正在加载 Grounding DINO 模型: {self.model_dir}")
        
        try:
            # 加载图像处理器（负责图像预处理和结果后处理）
            self.processor = AutoProcessor.from_pretrained(self.model_dir)
            # 加载模型并移动到指定设备
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_dir).to(self.device)
            # 设置为评估模式（禁用 dropout 等训练专用层）
            self.model.eval()
            if self.logger:
                self.logger.info(f"[系统] 模型加载成功，设备: {self.device}")
            else:
                print(f"[系统] 模型加载成功，设备: {self.device}")
            return True
        except Exception as e:
            if self.logger:
                self.logger.error(f"[错误] 模型加载失败: {str(e)}")
            else:
                print(f"[错误] 模型加载失败: {str(e)}")
            return False
    
    def detect(self, image_paths, prompt="defect", threshold=None):
        """批量检测图片中的目标

        对输入的图片列表进行批量目标检测，一次前向推理完成所有图片的检测。
        比单张串行调用效率更高，特别是在使用 GPU 时。

        检测流程：
        1. 加载所有图片并转换为 PIL Image
        2. 使用 processor 对图片和文本进行预处理
        3. 将处理后的数据输入模型进行前向推理
        4. 使用 processor 对模型输出进行后处理
        5. 根据阈值过滤检测结果
        6. 返回结构化的检测结果

        Args:
            image_paths: 图片路径列表
            prompt: 检测提示词（英文，多个目标用 ". " 分隔）
                   例如："crack. scratch. corrosion."
            threshold: 置信度阈值，不指定则使用默认值

        Returns:
            dict: 检测结果字典，包含：
                - success: 是否成功
                - batch_size: 批量大小
                - threshold: 使用的阈值
                - prompt: 使用的提示词
                - results: 每张图片的检测结果列表
        """
        # 懒加载模型：第一次调用时加载
        if self.model is None:
            if not self.load_model():
                return {"success": False, "error": "模型未加载"}
        
        # 使用指定阈值或默认阈值
        threshold = threshold or self.threshold
        
        if self.logger:
            self.logger.info(f"[GroundingDINO] 开始检测，prompt='{prompt}', threshold={threshold}")
        
        # 加载所有图片
        pil_images = []
        file_names = []
        for img_path in image_paths:
            with open(img_path, "rb") as f:
                img_bytes = f.read()
            # 从字节流加载图片并转换为 RGB 模式
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            pil_images.append(img)
            file_names.append(os.path.basename(img_path))
        
        if self.logger:
            self.logger.info(f"[GroundingDINO] 加载了{len(pil_images)}张图片")
        
        batch_size = len(pil_images)
        
        # 使用 processor 进行预处理：将图片和文本转换为模型输入格式
        inputs = self.processor(
            images=pil_images,
            text=prompt,
            return_tensors="pt",  # 返回 PyTorch 张量
        ).to(self.device)
        
        if self.logger:
            self.logger.info(f"[GroundingDINO] 输入处理完成，开始推理...")
        
        # 前向推理（禁用梯度计算，提高速度）
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                box_threshold=threshold,   # 框置信度阈值
                text_threshold=threshold,  # 文本匹配阈值
            )
        
        if self.logger:
            self.logger.info(f"[GroundingDINO] 推理完成，开始后处理...")
        
        # 后处理：将模型输出转换为人类可读的检测结果
        # target_sizes 指定每张图片的原始尺寸，用于将相对坐标转换为绝对坐标
        results_list = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, target_sizes=[img.size[::-1] for img in pil_images]
        )
        
        # 整理检测结果
        batch_results = []
        for idx, (result, img, fname) in enumerate(zip(results_list, pil_images, file_names)):
            # 将张量转换为 Python 列表
            boxes = result["boxes"].cpu().numpy().tolist()
            labels = result["labels"]
            scores = result["scores"].cpu().numpy().tolist()
            
            if self.logger:
                self.logger.info(f"[GroundingDINO] {fname}: 检测到{len(boxes)}个目标(过滤前)")
            
            # 根据阈值二次过滤检测结果
            detections = []
            for box, label, score in zip(boxes, labels, scores):
                if score >= threshold:
                    detections.append({
                        "label": label,
                        "score": round(float(score), 4),
                        "bbox": [round(float(x), 2) for x in box],
                    })
            
            if self.logger:
                self.logger.info(f"[GroundingDINO] {fname}: 过滤后保留{len(detections)}个目标")
            
            batch_results.append({
                "index": idx,
                "filename": fname,
                "image_size": {"width": img.width, "height": img.height},
                "detections": detections,
                "count": len(detections),
            })
        
        total_detections = sum(len(r["detections"]) for r in batch_results)
        if self.logger:
            self.logger.info(f"[GroundingDINO] 检测完成，共检测{total_detections}个目标")
        
        return {
            "success": True,
            "batch_size": batch_size,
            "threshold": threshold,
            "prompt": prompt,
            "results": batch_results,
        }


class GDinoRequestHandler(BaseHTTPRequestHandler):
    """Grounding DINO HTTP 请求处理器类

    继承自 BaseHTTPRequestHandler，实现了 HTTP 服务的请求处理逻辑。
    支持健康检查和目标检测两个接口。

    类变量说明：
        processor: 图像处理器实例（全局共享）
        model: 模型实例（全局共享）
        device: 运行设备（cuda/cpu）
        model_dir: 模型文件目录
        host: 监听地址
        port: 监听端口
        threshold: 检测置信度阈值
        max_batch_size: 最大批处理大小

    接口列表：
        GET /health - 健康检查
        POST /api/detect - 目标检测
        OPTIONS * - CORS 预检请求
    """
    
    # 类变量：所有请求处理器实例共享这些资源
    processor = None
    model = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "grounding-dino-tiny")
    host = "0.0.0.0"
    port = 8001
    threshold = 0.3
    max_batch_size = 16
    
    def _send_json(self, data, status_code=200):
        """发送 JSON 格式的 HTTP 响应

        统一的响应发送方法，设置正确的 Content-Type 和 CORS 头。

        Args:
            data: 要发送的数据（字典或列表）
            status_code: HTTP 状态码，默认 200
        """
        # 将数据序列化为 JSON 字符串（ensure_ascii=False 支持中文）
        response_body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response_body)))
        # CORS 头：允许跨域请求
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(response_body)
    
    def do_OPTIONS(self):
        """处理 OPTIONS 请求（CORS 预检请求）

        浏览器在发送跨域 POST 请求前会先发送 OPTIONS 预检请求，
        这里返回 200 表示允许跨域访问。
        """
        self._send_json({"status": "ok"})
    
    def do_GET(self):
        """处理 GET 请求

        当前仅支持 /health 健康检查接口。
        """
        parsed_path = urlparse(self.path).path
        if parsed_path == "/health":
            # 健康检查接口：返回服务状态信息
            self._send_json({
                "success": True,
                "status": "running",
                "device": self.device,
                "model": "grounding-dino-tiny",
                "max_batch_size": self.max_batch_size,
            })
        else:
            self._send_json({"success": False, "message": "接口不存在"}, 404)
    
    def do_POST(self):
        """处理 POST 请求（目标检测接口）

        接收 multipart/form-data 格式的请求，包含图片和检测参数。
        支持批量上传多张图片，一次推理完成所有检测。

        请求参数（form-data）：
            - image: 图片文件（可多个）
            - prompt: 检测提示词（英文）
            - threshold: 置信度阈值（可选）
        """
        parsed_path = urlparse(self.path).path
        # 仅处理 /api/detect 接口
        if parsed_path != "/api/detect":
            self._send_json({"success": False, "message": "接口不存在"}, 404)
            return
        
        try:
            # 验证 Content-Type 必须是 multipart/form-data
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type:
                self._send_json(
                    {"success": False, "message": "仅支持 multipart/form-data 格式"},
                    400,
                )
                return
            
            # 读取请求体
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            
            # 使用 email.parser 解析 multipart 表单数据
            msg = BytesParser(policy=default).parsebytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
            
            # 初始化参数
            prompt = "defect"
            threshold = self.threshold
            file_items = []
            
            # 解析 multipart 消息的各个部分
            if msg.is_multipart():
                for part in msg.walk():
                    content_disposition = part.get("Content-Disposition", "")
                    if "form-data" in content_disposition:
                        # 提取字段名
                        match = re.search(r'name="([^"]+)"', content_disposition)
                        if match:
                            name = match.group(1)
                            if name == "prompt":
                                # 文本提示词
                                prompt = part.get_content()
                            elif name == "threshold":
                                # 置信度阈值
                                threshold = float(part.get_content())
                            elif name == "image":
                                # 图片文件
                                filename_match = re.search(r'filename="([^"]+)"', content_disposition)
                                filename = filename_match.group(1) if filename_match else "unknown"
                                file_items.append({"filename": filename, "content": part.get_content()})
            
            # 检查批量大小是否超限
            if len(file_items) > self.max_batch_size:
                self._send_json({
                    "success": False,
                    "message": f"单次最多支持 {self.max_batch_size} 张图片，当前上传 {len(file_items)} 张",
                }, 400)
                return
            
            # 加载所有图片为 PIL Image 对象
            pil_images = []
            file_names = []
            for item in file_items:
                img_bytes = item["content"]
                # 处理字符串类型的情况（某些解析器可能返回字符串）
                if isinstance(img_bytes, str):
                    img_bytes = img_bytes.encode("latin-1")
                # 从字节流加载图片
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                pil_images.append(img)
                file_names.append(item["filename"] or "unknown")
            
            batch_size = len(pil_images)
            
            # 图像和文本预处理
            inputs = self.processor(
                images=pil_images,
                text=prompt,
                return_tensors="pt",
            ).to(self.device)
            
            self.log_message("[GroundingDINO] 接收到请求: prompt='%s', threshold=%s, 图片数=%d", prompt, threshold, batch_size)
            
            # 模型推理（禁用梯度计算）
            with torch.no_grad():
                outputs = self.model(
                    **inputs,
                    box_threshold=threshold,
                    text_threshold=threshold,
                )
            
            self.log_message("[GroundingDINO] 推理完成，开始后处理...")
            
            # 后处理：将模型输出转换为检测结果
            results_list = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, target_sizes=[img.size[::-1] for img in pil_images]
            )
            
            # 整理结果
            batch_results = []
            total_det = 0
            for idx, (result, img, fname) in enumerate(zip(results_list, pil_images, file_names)):
                boxes = result["boxes"].cpu().numpy().tolist()
                labels = result["labels"]
                scores = result["scores"].cpu().numpy().tolist()
                
                self.log_message("[GroundingDINO] %s: 检测到%d个目标(过滤前)", fname, len(boxes))
                
                # 根据阈值过滤检测结果
                detections = []
                for box, label, score in zip(boxes, labels, scores):
                    if score >= threshold:
                        detections.append({
                            "label": label,
                            "score": round(float(score), 4),
                            "bbox": [round(float(x), 2) for x in box],
                        })
                
                self.log_message("[GroundingDINO] %s: 过滤后保留%d个目标", fname, len(detections))
                total_det += len(detections)
                batch_results.append({
                    "index": idx,
                    "filename": fname,
                    "image_size": {"width": img.width, "height": img.height},
                    "detections": detections,
                    "count": len(detections),
                })
            
            self.log_message("[GroundingDINO] 检测完成，共检测%d个目标(过滤后)", total_det)
            # 返回 JSON 响应
            self._send_json({
                "success": True,
                "batch_size": batch_size,
                "threshold": threshold,
                "prompt": prompt,
                "results": batch_results,
            })
        
        except Exception as e:
            # 处理异常，返回 500 错误
            self._send_json(
                {"success": False, "message": "批量检测失败", "error": str(e)}, 500
            )
    
    def log_message(self, format, *args):
        """禁用默认的日志输出

        重写 BaseHTTPRequestHandler 的 log_message 方法，
        避免默认的 stderr 日志输出。如果需要日志，可以在
        外部通过 logger 配置。
        """
        return


def run_server(model_dir=None, host="0.0.0.0", port=8001):
    """启动 Grounding DINO HTTP 服务

    这是服务的入口函数，负责：
    1. 配置服务参数（模型目录、监听地址、端口）
    2. 加载 Grounding DINO 模型
    3. 启动 HTTP 服务器并开始监听请求

    Args:
        model_dir: 模型文件目录，不指定则使用默认路径
        host: 监听地址，默认 "0.0.0.0"
        port: 监听端口，默认 8001
    """
    # 配置类变量
    if model_dir:
        GDinoRequestHandler.model_dir = model_dir
    GDinoRequestHandler.host = host
    GDinoRequestHandler.port = port
    
    # 加载模型
    print(f"[系统] 正在加载 Grounding DINO 模型: {GDinoRequestHandler.model_dir}")
    try:
        GDinoRequestHandler.processor = AutoProcessor.from_pretrained(GDinoRequestHandler.model_dir)
        GDinoRequestHandler.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            GDinoRequestHandler.model_dir
        ).to(GDinoRequestHandler.device)
        GDinoRequestHandler.model.eval()
        print(f"[系统] 模型加载成功，设备: {GDinoRequestHandler.device}")
    except Exception as e:
        print(f"[错误] 模型加载失败: {str(e)}")
        sys.exit(1)
    
    # 启动 HTTP 服务器
    server = HTTPServer((host, port), GDinoRequestHandler)
    print(f"[系统] Grounding DINO 批量推理服务已启动")
    print(f"[系统] 监听地址: http://{host}:{port}")
    print(f"[系统] 检测接口: POST http://127.0.0.1:{port}/api/detect (支持单张/批量)")
    print(f"[系统] 健康检查: GET  http://127.0.0.1:{port}/health")
    print("-" * 60)
    
    try:
        # 开始服务循环（阻塞直到收到终止信号）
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
    parser = argparse.ArgumentParser(description="Grounding DINO Service")
    parser.add_argument("--model_dir", type=str, default=None, help="模型目录")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8001, help="监听端口")
    args = parser.parse_args()
    
    run_server(model_dir=args.model_dir, host=args.host, port=args.port)
