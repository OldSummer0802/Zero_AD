#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
普通模式:故障检测核心服务模块
本模块实现了Zero_AD系统-普通模式的故障检测的核心逻辑，整合了多种检测方法并提供统一的检测接口。

主要功能：
    - 支持 Patchcore 无监督异常检测（基于正样本学习）
    - 支持 Grounding DINO 零样本目标检测（基于文本描述）
    - 支持 Qwen-VL 多模态大模型二次判定和异常描述生成
    - 并发执行多种检测方法，提高检测效率
    - 三级阈值判定机制，确保检测准确性

检测流程概述：
    1. 获取待检测图片列表和正样本图片列表/异常故障形态描述
    2. 根据获取到的输入选择检测方法（Patchcore / Grounding DINO / 两者并发）
    3. 执行检测并收集各方法的检测结果
    4. 合并检测结果，根据阈值规则进行初步筛选判定
    5. 对处于模糊区间的结果调用 Qwen-VL 进行二次判定
    6. 调用Qwen-vl为异常图片生成详细的异常文本描述
    7. 保存故障检测结果图像和描述文本

阈值规则：
    Patchcore:
        - 置信度 >= config.PATCHCORE_LOW_THRESHOLD：直接判定为异常
        - 置信度在 [config.PATCHCORE_LOW_THRESHOLD, config.PATCHCORE_HIGH_THRESHOLD) 区间：需要 Qwen-VL 二次判定
        - 置信度 < config.PATCHCORE_LOW_THRESHOLD：判定为正常

    Grounding DINO:
        - 置信度 >= config.GROUNDING_DINO_THRESHOLD_LOW：直接判定为异常
        - 置信度在 [config.GROUNDING_DINO_THRESHOLD_LOW, config.GROUNDING_DINO_THRESHOLD_HIGH) 区间：需要 Qwen-VL 二次判定
        - 置信度 < config.GROUNDING_DINO_THRESHOLD_LOW：判定为正常

坐标系说明：
    系统中存在两种坐标系：
    1. 原图坐标系：以原始图片像素为单位，x/y 范围为图片实际宽高
    2. 归一化1000x1000坐标系：将图片归一化到 1000x1000 的虚拟坐标系
       用于 Qwen-VL 模型的统一坐标输入输出格式
    坐标转换公式：
        原图 -> 归一化：x_1000 = int(x_orig * 1000 / img_width)
        归一化 -> 原图：x_orig = int(x_1000 * img_width / 1000)
"""

import os
import json
import concurrent.futures
from typing import List, Dict, Any, Optional
from PIL import Image, ImageDraw

from .patchcore_service import PatchcoreService
from .qwen_vl_service import QwenVLService


# 普通模式-故障检测核心服务类
class DetectionService:
    """故障检测核心服务类

    该类是整个故障检测系统的核心调度器，负责协调各个检测组件的工作，
    包括 Patchcore 无监督检测、Grounding DINO 目标检测和 Qwen-VL 二次判定。

    主要职责：
        - 管理检测方法的选择与并发执行
        - 实现三级阈值判定逻辑
        - 协调 Qwen-VL 进行二次判定和描述生成
        - 保存检测结果（标注图像 + 描述文本）

    属性：
        config: 系统配置对象，包含各检测方法的阈值、地址等参数
        logger: 日志记录器对象
        patchcore: Patchcore 异常检测服务实例
        qwen_vl: Qwen-VL 多模态大模型服务实例
    """

    def __init__(self, config, logger=None):
        """初始化故障检测服务

        Args:
            config: 配置对象，需包含以下属性：
                - PATCHCORE_LOW_THRESHOLD: Patchcore 低阈值
                - PATCHCORE_HIGH_THRESHOLD: Patchcore 高阈值
                - GROUNDING_DINO_THRESHOLD: Grounding DINO 默认阈值
                - GROUNDING_DINO_LOW_THRESHOLD: Grounding DINO 低阈值
                - GROUNDING_DINO_HIGH_THRESHOLD: Grounding DINO 高阈值
                - GROUNDING_DINO_HOST: Grounding DINO 服务地址
                - GROUNDING_DINO_PORT: Grounding DINO 服务端口
                - QWEN_VL_ABNORMAL_CONFIDENCE: Qwen-VL 判定异常时的置信度
            logger: 日志对象，用于记录检测过程中的日志信息
        """
        self.config = config
        self.logger = logger
        self.patchcore = PatchcoreService(config, logger)
        self.qwen_vl = QwenVLService(config, logger)

    def _get_image_files(self, directory: str) -> List[str]:
        """递归获取目录下所有图片文件

        遍历指定目录及其子目录，收集所有支持格式的图片文件路径。
        支持的格式：.jpg, .jpeg, .png

        Args:
            directory: 要扫描的目录路径

        Returns:
            图片文件绝对路径列表，如果目录不存在则返回空列表
        """
        image_files = []
        if not os.path.exists(directory):
            if self.logger:
                self.logger.warning(f"目录不存在: {directory}")
            return image_files

        # 递归遍历目录树
        for root, dirs, files in os.walk(directory):
            for file_name in files:
                # 不区分大小写地检查文件扩展名
                if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    image_files.append(os.path.join(root, file_name))
        return image_files

    # 普通模式-运行Patchcore检测
    def _run_patchcore(self, normal_dir: str, test_dir: str) -> List[Dict[str, Any]]:
        """运行 Patchcore 无监督异常检测

        Patchcore 是一种基于内存的无监督异常检测算法，通过学习正常样本的特征分布，
        检测测试样本中与正常模式不符的异常区域。

        Args:
            normal_dir: 正样本图片目录，用于训练特征记忆库
            test_dir: 待检测图片目录

        Returns:
            Patchcore 检测结果列表，每个结果包含：
                - filename: 文件名
                - original_path: 原始路径
                - status: 状态
                - confidence: 置信度
                - method: 检测方法（"patchcore"）
                - bboxes: 边界框列表
                - mask: 异常掩码
        """
        return self.patchcore.detect(
            normal_dir, test_dir, threshold=self.config.PATCHCORE_LOW_THRESHOLD
        )

    def _run_grounding(
        self, test_images: List[str], prompt: str
    ) -> List[Dict[str, Any]]:
        """运行 Grounding DINO 零样本目标检测

        通过 HTTP 接口调用 Grounding DINO 服务，根据文本提示词检测图片中的目标物体。
        Grounding DINO 是一种开放词汇目标检测模型，可以根据任意文本描述检测物体。

        Args:
            test_images: 待检测图片路径列表
            prompt: Grounding DINO 格式的检测提示词
                   （英文短语，多个目标用 ". " 分隔）

        Returns:
            Grounding DINO 检测结果列表，每个结果包含：
                - filename: 文件名
                - original_path: 原始路径
                - status: 状态
                - confidence: 置信度（取所有检测框中的最高分）
                - method: 检测方法（"grounding_dino"）
                - bboxes: 边界框列表
                - labels: 标签列表
                - image_size: 图片尺寸信息
        """
        import requests

        results = []
        # 构造 Grounding DINO 服务的检测接口 URL
        url = f"http://{self.config.GROUNDING_DINO_HOST}:{self.config.GROUNDING_DINO_PORT}/api/detect"

        if self.logger:
            self.logger.info(
                f"Grounding DINO请求：URL={url}, prompt='{prompt}', threshold={self.config.GROUNDING_DINO_THRESHOLD}"
            )

        # 逐个处理每张图片（当前版本为单张串行调用）
        for img_path in test_images:
            with open(img_path, "rb") as f:
                # 构造 multipart/form-data 格式的请求
                files = {"image": (os.path.basename(img_path), f, "image/jpeg")}
                data = {
                    "prompt": prompt,
                    "threshold": self.config.GROUNDING_DINO_THRESHOLD,
                }

                try:
                    if self.logger:
                        self.logger.info(
                            f"Grounding DINO检测：{os.path.basename(img_path)}，发送请求..."
                        )
                    # 发送 HTTP POST 请求进行检测
                    response = requests.post(url, files=files, data=data, timeout=60)

                    if self.logger:
                        self.logger.info(
                            f"Grounding DINO响应：status={response.status_code}"
                        )

                    # 处理成功响应
                    if response.status_code == 200:
                        result = response.json()
                        if self.logger:
                            self.logger.info(
                                f"Grounding DINO结果：success={result.get('success')}, 检测数量={len(result.get('results', []))}"
                            )

                        # 解析检测结果
                        if result.get("success") and result.get("results"):
                            det_result = result["results"][0]
                            detections = det_result.get("detections", [])
                            bboxes = [det["bbox"] for det in detections]
                            scores = [det["score"] for det in detections]
                            labels = [det["label"] for det in detections]

                            if self.logger:
                                self.logger.info(
                                    f"Grounding DINO检测到{len(detections)}个目标：labels={labels}, scores={scores}"
                                )

                            # 判定状态：有检测框则为异常
                            status = "异常" if bboxes else "正常"
                            # 置信度取所有检测框中的最高分
                            confidence = max(scores) if scores else 0.0

                            results.append(
                                {
                                    "filename": os.path.basename(img_path),
                                    "original_path": img_path,
                                    "status": status,
                                    "confidence": confidence,
                                    "method": "grounding_dino",
                                    "bboxes": bboxes,
                                    "labels": labels,
                                    "image_size": det_result.get("image_size", {}),
                                }
                            )

                            if self.logger:
                                self.logger.info(
                                    f"Grounding DINO检测：{os.path.basename(img_path)} - {status}，置信度={confidence:.4f}"
                                )
                        else:
                            if self.logger:
                                self.logger.warning(
                                    f"Grounding DINO检测失败：{result.get('message', '未知错误')}"
                                )
                    else:
                        if self.logger:
                            self.logger.error(
                                f"Grounding DINO HTTP错误：{response.status_code} - {response.text}"
                            )
                except Exception as e:
                    if self.logger:
                        self.logger.error(
                            f"Grounding DINO检测失败 {img_path}: {str(e)}"
                        )

        return results

    # 普通模式-合并检测结果并进行二次判定
    def _merge_and_judge(
        self, all_detections: Dict[str, List[Dict]], detect_images: List[str]
    ) -> List[Dict[str, Any]]:
        """合并多种检测方法的结果并进行综合判定

        该方法实现了核心的三级判定逻辑：
        1. 遍历每种检测方法的结果
        2. 根据阈值规则进行初步判定
           - 高置信度（>=高阈值）：直接判定异常
           - 中置信度（[低阈值, 高阈值)）：标记需要二次判定
           - 低置信度（<低阈值）：判定正常
        3. 如果有任何方法标记需要二次判定，且尚未被直接判定为异常，
           则调用 Qwen-VL 进行二次判定
        4. 合并所有异常边界框

        Args:
            all_detections: 所有检测结果字典，key 为文件名，value 为各方法检测结果列表
            detect_images: 待检测图片路径列表（用于确保所有图片都有结果）

        Returns:
            合并后的检测结果列表
        """
        results = []

        for img_path in detect_images:
            filename = os.path.basename(img_path)
            detections = all_detections.get(filename, [])
            process_log = []

            if self.logger:
                self.logger.info(
                    f"普通模式-故障检测结果合并：{filename}，检测方法数={len(detections)}"
                )

            # 没有执行任何检测方法，直接返回正常
            if not detections:
                process_log.append(
                    "普通模式-故障检测：图像未执行任何检测方法，默认判定为正常"
                )
                results.append(
                    {
                        "filename": filename,
                        "original_path": img_path,
                        "status": "正常",
                        "confidence": 0.0,
                        "method": "none",
                        "bboxes": [],
                        "description": "",
                        "process_log": process_log,
                    }
                )
                continue

            # 收集所有检测到的边界框和使用的方法
            all_bboxes = []
            methods = []
            method_confidences = {}

            for det in detections:
                all_bboxes.extend(det.get("bboxes", []))
                methods.append(det["method"])
                method_confidences[det["method"]] = det["confidence"]

            # 初始化最终结果
            final_status = "正常"
            final_bboxes = []
            # 使用所有检测方法中的最高置信度作为初始值，确保正常图片也显示模型真实输出的置信度
            final_confidence = max(method_confidences.values(), default=1.0)

            # 标记是否需要 Qwen-VL 二次判定
            need_qwen = False
            qwen_reason = ""

            # 遍历每种检测方法的结果，应用阈值规则
            for det in detections:
                method = det["method"]
                confidence = det["confidence"]

                # Patchcore 阈值规则
                if method == "patchcore":
                    high_thresh = self.config.PATCHCORE_HIGH_THRESHOLD
                    low_thresh = self.config.PATCHCORE_LOW_THRESHOLD
                    # 高置信度：直接判定异常
                    if confidence >= high_thresh:
                        final_status = "异常"
                        final_confidence = max(final_confidence, confidence)
                        final_bboxes.extend(det.get("bboxes", []))
                        process_log.append(
                            f"普通模式-故障检测：Patchcore检测：置信度={confidence:.4f} >= {high_thresh}，直接判定异常"
                        )
                    # 中等置信度：需要二次判定
                    elif low_thresh <= confidence < high_thresh:
                        need_qwen = True
                        qwen_reason = f"普通模式-故障检测：Patchcore检测：置信度={confidence:.4f} 在[{low_thresh},{high_thresh})区间"
                        process_log.append(qwen_reason)
                    # 低置信度：正常
                    else:
                        process_log.append(
                            f"普通模式-故障检测：Patchcore检测：置信度={confidence:.4f} < {low_thresh}，判定正常"
                        )

                # Grounding DINO 阈值规则
                elif method == "grounding_dino":
                    high_thresh = self.config.GROUNDING_DINO_HIGH_THRESHOLD
                    low_thresh = self.config.GROUNDING_DINO_LOW_THRESHOLD
                    # 高置信度：直接判定异常
                    if confidence >= high_thresh:
                        final_status = "异常"
                        final_confidence = max(final_confidence, confidence)
                        final_bboxes.extend(det.get("bboxes", []))
                        process_log.append(
                            f"普通模式-故障检测：Grounding DINO检测：置信度={confidence:.4f} >= {high_thresh}，直接判定异常"
                        )
                    # 中等置信度：需要二次判定
                    elif low_thresh <= confidence < high_thresh:
                        need_qwen = True
                        qwen_reason = f"普通模式-故障检测：Grounding DINO检测：置信度={confidence:.4f} 在[{low_thresh},{high_thresh})区间"
                        process_log.append(qwen_reason)
                    # 低置信度：正常
                    else:
                        process_log.append(
                            f"普通模式-故障检测：Grounding DINO检测：置信度={confidence:.4f} < {low_thresh}，判定正常"
                        )

            # 如果需要二次判定且尚未被直接判定为异常，则调用 Qwen-VL
            if need_qwen and final_status != "异常":
                if self.logger:
                    self.logger.info(
                        f"普通模式-故障检测：合并结果：{filename} - {qwen_reason}，需要qwen-vl二次判定"
                    )
                process_log.append("普通模式-故障检测：开始Qwen-VL二次判定")

                # 调用 Qwen-VL 进行二次判定
                qwen_result = self.qwen_vl.detect_abnormality(img_path)
                if qwen_result.get("is_abnormal"):
                    final_status = "异常"
                    final_confidence = self.config.QWEN_VL_ABNORMAL_CONFIDENCE
                    # Qwen-VL 返回的是归一化 1000x1000 坐标系的边界框
                    qwen_bboxes_1000 = qwen_result.get("bboxes", [])
                    if qwen_bboxes_1000:
                        # 将归一化坐标转换回原图坐标
                        img = Image.open(img_path)
                        img_width, img_height = img.size
                        qwen_bboxes = []
                        for bbox_1000 in qwen_bboxes_1000:
                            x1, y1, x2, y2 = bbox_1000
                            # 坐标转换：归一化1000x1000 -> 原图坐标系
                            x1_orig = int(x1 * img_width / 1000)
                            y1_orig = int(y1 * img_height / 1000)
                            x2_orig = int(x2 * img_width / 1000)
                            y2_orig = int(y2 * img_height / 1000)
                            qwen_bboxes.append([x1_orig, y1_orig, x2_orig, y2_orig])
                        final_bboxes.extend(qwen_bboxes)
                    process_log.append("普通模式-故障检测：Qwen-VL二次判定：异常")
                    if self.logger:
                        self.logger.info(
                            f"普通模式-故障检测：二次判定：{filename} - Qwen-VL判定为异常"
                        )
                else:
                    process_log.append("普通模式-故障检测：Qwen-VL二次判定：正常")
                    if self.logger:
                        self.logger.info(
                            f"普通模式-故障检测：二次判定：{filename} - Qwen-VL判定为正常"
                        )

            results.append(
                {
                    "filename": filename,
                    "original_path": img_path,
                    "status": final_status,
                    "confidence": round(final_confidence, 4),
                    "method": ", ".join(methods),
                    "bboxes": final_bboxes,
                    "description": "",
                    "process_log": process_log,
                }
            )

        return results

    # 调用qwen-vl获取异常图像的具体文本描述
    def _get_abnormal_descriptions(
        self, results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """为异常图片生成详细的异常描述

        调用 Qwen-VL 模型，根据异常区域的边界框生成自然语言描述。
        为了统一输入格式，需要将原图坐标系的边界框转换为归一化 1000x1000 坐标系。

        Args:
            results: 检测结果列表

        Returns:
            更新后的检测结果列表，添加了 description 字段
        """
        for result in results:
            # 只为异常图片生成描述
            if result["status"] == "异常":
                if self.logger:
                    self.logger.info(
                        f"普通模式-故障检测：获取异常图像的详细描述：{result['filename']}"
                    )

                # 将原图坐标转换为归一化 1000x1000 坐标系
                bboxes_1000 = []
                if result.get("bboxes"):
                    img = Image.open(result["original_path"])
                    img_width, img_height = img.size
                    for bbox in result["bboxes"]:
                        x1, y1, x2, y2 = bbox
                        # 坐标转换：原图 -> 归一化1000x1000
                        x1_1000 = int(x1 * 1000 / img_width)
                        y1_1000 = int(y1 * 1000 / img_height)
                        x2_1000 = int(x2 * 1000 / img_width)
                        y2_1000 = int(y2 * 1000 / img_height)
                        bboxes_1000.append([x1_1000, y1_1000, x2_1000, y2_1000])

                # 调用 Qwen-VL 获取异常描述
                bbox_str = json.dumps(bboxes_1000) if bboxes_1000 else "[]"
                description = self.qwen_vl.get_abnormal_description(
                    result["original_path"], bbox_str
                )

                result["description"] = description

        return results

    def _save_results(
        self, results: List[Dict[str, Any]], detect_dir: str
    ) -> List[Dict[str, Any]]:
        """保存检测结果

        将检测结果保存到文件系统，包括：
        1. 标注了异常区域的结果图像（黄色矩形框）
        2. 异常描述文本文件

        保存目录结构：
            detect_dir/
                ../results/
                    img/    - 标注后的图片
                    text/   - 描述文本文件

        Args:
            results: 检测结果列表
            detect_dir: 待检测目录路径（用于确定结果保存位置）

        Returns:
            更新后的结果列表，添加了 result_image_path 和 text_path 字段
        """
        # 构造结果保存目录（在检测目录的上级目录下创建 results 文件夹）
        timestamp_dir = os.path.dirname(detect_dir)
        results_dir = os.path.join(timestamp_dir, "results")
        img_dir = os.path.join(results_dir, "img")
        text_dir = os.path.join(results_dir, "text")

        # 创建目录，exist_ok=True 表示目录已存在时不报错
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(text_dir, exist_ok=True)

        for result in results:
            original_path = result["original_path"]
            filename = result["filename"]
            base_name = os.path.splitext(filename)[0]

            # 打开图片并转换为 RGB 模式
            img = Image.open(original_path).convert("RGB")
            draw = ImageDraw.Draw(img)
            img_width, img_height = img.size

            # 如果是异常且有边界框，则在图上绘制黄色矩形标注
            if result["status"] == "异常" and result["bboxes"]:
                for bbox in result["bboxes"]:
                    x1, y1, x2, y2 = bbox

                    # 确保边界框坐标在图片范围内（防止越界）
                    x1 = max(0, min(int(x1), img_width - 1))
                    y1 = max(0, min(int(y1), img_height - 1))
                    x2 = max(0, min(int(x2), img_width - 1))
                    y2 = max(0, min(int(y2), img_height - 1))

                    # 绘制黄色矩形框，线宽3像素
                    draw.rectangle([x1, y1, x2, y2], outline="yellow", width=3)

            # 保存标注后的结果图像
            result_img_path = os.path.join(img_dir, filename)
            img.save(result_img_path)

            # 保存异常描述文本
            text_path = os.path.join(text_dir, f"{base_name}.txt")
            with open(text_path, "w", encoding="utf-8") as f:
                f.write(result.get("description", "未检测到异常"))

            # 在结果中记录保存路径
            result["result_image_path"] = result_img_path
            result["text_path"] = text_path

        return results

    # 普通模式 故障检测总入口
    def detect(
        self,
        detect_dir: str,
        normal_dir: Optional[str] = None,
        description: Optional[str] = "",
    ) -> List[Dict[str, Any]]:
        """执行完整的普通模式故障检测流程

        这是普通模式故障检测服务的主入口方法，
        执行从图片加载到结果保存的完整检测流程。
        根据输入参数自动选择检测方法：
        - 有正样本目录 -> 启用 Patchcore 检测
        - 有异常描述 -> 启用 Grounding DINO 检测
        - 两者都有 -> 并发执行两种检测

        Args:
            detect_dir: 待检测图片目录路径
            normal_dir: 正样本图片目录路径，用于 Patchcore 训练
            description: 异常描述文本，用于 Grounding DINO 目标检测

        Returns:
            检测结果列表，每个元素是一个字典，包含：
                - filename: 图片文件名
                - original_path: 原始图片路径
                - status: 检测状态（"正常" / "异常"）
                - confidence: 最终置信度
                - method: 使用的检测方法
                - bboxes: 异常区域边界框列表
                - description: 异常描述文本
                - process_log: 检测过程日志
                - result_image_path: 带有检测框的故障检测结果图像路径
                - text_path: 故障检测结果异常描述文本文件存储路径
        """

        if self.logger:
            self.logger.info(
                f"普通模式-故障检测：开始，待检测目录={detect_dir}，正样本目录={normal_dir}，描述={description}"
            )

        results = []

        if self.logger:
            self.logger.info("普通模式-故障检测：获取待检测图片列表")

        # 获取待检测目录下的所有图片文件
        detect_images = self._get_image_files(detect_dir)
        if not detect_images:
            if self.logger:
                self.logger.warning("普通模式-故障检测：待检测目录为空")
            return results

        if self.logger:
            self.logger.info(
                f"普通模式-故障检测：获取到{len(detect_images)}张待检测图片"
            )

        # 获取正样本图片列表（如果提供了正样本目录）
        normal_images = []
        if normal_dir:
            if self.logger:
                self.logger.info("普通模式-故障检测：获取正样本图片列表")
            normal_images = self._get_image_files(normal_dir)
            if self.logger:
                self.logger.info(
                    f"普通模式-故障检测：获取到{len(normal_images)}张正样本图片"
                )

        # 根据可用资源决定使用哪些检测方法
        use_patchcore = len(normal_images) > 0
        use_grounding = bool(description)

        if self.logger:
            self.logger.info(
                f"普通模式-故障检测：检测方法选择 - Patchcore={use_patchcore}，Grounding DINO={use_grounding}"
            )

        all_detections = {}

        # 两种检测方法都启用时，使用线程池并发执行，提高效率
        if use_patchcore and use_grounding:
            if self.logger:
                self.logger.info(
                    "普通模式-故障检测：并发执行Patchcore和Grounding DINO检测"
                )

            # 使用 Qwen-VL 将用户描述转换为 Grounding DINO 要求的格式
            grounding_prompt = description
            if self.logger:
                self.logger.info(
                    f"普通模式-故障检测：转换Grounding DINO提示词，用户输入原文本='{description}'"
                )
            try:
                grounding_prompt = self.qwen_vl.convert_to_grounding_prompt(description)
                if self.logger:
                    self.logger.info(
                        f"普通模式-故障检测：Grounding DINO提示词转换完成 ='{grounding_prompt}'"
                    )
            except Exception as e:
                if self.logger:
                    self.logger.warning(
                        f"普通模式-故障检测：Grounding DINO提示词转换失败，使用通用故障检测文本: {e}"
                    )
                grounding_prompt = "defect."

            # 使用线程池并发执行两种检测
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                patchcore_future = executor.submit(
                    self._run_patchcore, normal_dir, detect_dir
                )
                grounding_future = executor.submit(
                    self._run_grounding, detect_images, grounding_prompt
                )

                # 等待两个任务完成并获取结果
                patchcore_results = patchcore_future.result()
                grounding_results = grounding_future.result()

            # 收集 Patchcore 检测结果，按文件名分组
            for result in patchcore_results:
                key = result["filename"]
                if key not in all_detections:
                    all_detections[key] = []
                all_detections[key].append(result)

            # 收集 Grounding DINO 检测结果，按文件名分组
            for result in grounding_results:
                key = result["filename"]
                if key not in all_detections:
                    all_detections[key] = []
                all_detections[key].append(result)

            if self.logger:
                self.logger.info(
                    f"普通模式-故障检测：并发检测完成，Patchcore={len(patchcore_results)}个结果，Grounding DINO={len(grounding_results)}个结果"
                )
        # 仅启用 Patchcore 检测
        elif use_patchcore:
            if self.logger:
                self.logger.info("普通模式-故障检测：开始执行Patchcore检测")
            patchcore_results = self._run_patchcore(normal_dir, detect_dir)
            for result in patchcore_results:
                key = result["filename"]
                if key not in all_detections:
                    all_detections[key] = []
                all_detections[key].append(result)
            if self.logger:
                self.logger.info(
                    f"普通模式-故障检测：Patchcore检测完成，得到{len(patchcore_results)}个结果"
                )
        # 仅启用 Grounding DINO 检测
        elif use_grounding:
            if self.logger:
                self.logger.info("普通模式-故障检测：开始执行Grounding DINO检测")

            # 转换提示词格式
            grounding_prompt = description
            if self.logger:
                self.logger.info(
                    f"普通模式-故障检测：获取Grounding DINO检测提示词，用户输入原文本='{description}'"
                )
            try:
                grounding_prompt = self.qwen_vl.convert_to_grounding_prompt(description)
                if self.logger:
                    self.logger.info(
                        f"普通模式-故障检测：Grounding DINO检测提示词转换完成 ='{grounding_prompt}'"
                    )
            except Exception as e:
                if self.logger:
                    self.logger.warning(
                        f"普通模式-故障检测：Grounding DINO提示词转换失败，使用通用故障检测文本: {e}"
                    )
                grounding_prompt = "defect."

            if self.logger:
                self.logger.info(
                    f"普通模式-故障检测：Grounding DINO检测参数 - prompt='{grounding_prompt}', threshold={self.config.GROUNDING_DINO_THRESHOLD}"
                )
            # 执行Grounding DINO检测
            grounding_results = self._run_grounding(detect_images, grounding_prompt)
            for result in grounding_results:
                key = result["filename"]
                if key not in all_detections:
                    all_detections[key] = []
                all_detections[key].append(result)
            if self.logger:
                self.logger.info(
                    f"普通模式-故障检测：Grounding DINO检测完成，得到{len(grounding_results)}个结果"
                )

        # 合并所有检测结果并判断是否需要调用qwen-vl进行二次判定
        if self.logger:
            self.logger.info(
                "普通模式-故障检测：合并检测结果并判断是否需要调用qwen-vl进行二次判定"
            )
        results = self._merge_and_judge(all_detections, detect_images)

        # 为异常图片生成详细描述
        if self.logger:
            self.logger.info("普通模式-故障检测：获取异常图像的详细描述")
        results = self._get_abnormal_descriptions(results)

        # 保存结果图像和描述文本
        if self.logger:
            self.logger.info("普通模式-故障检测：保存检测结果图像和描述")
        results = self._save_results(results, detect_dir)

        # 统计异常数量并记录日志
        abnormal_count = sum(1 for r in results if r["status"] == "异常")
        if self.logger:
            self.logger.info(
                f"普通模式-故障检测：完成，共检测{len(results)}张图片，其中{abnormal_count}张异常"
            )

        return results
