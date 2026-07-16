#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
普通模式-Patchcore 异常检测服务模块

本模块封装了 Patchcore 无监督异常检测算法，用于工业缺陷检测场景。

Patchcore 算法原理：
    Patchcore 是一种基于内存的无监督异常检测算法，其核心思想是：
    1. 特征提取：使用预训练的深度神经网络（如 ResNet）提取图片的局部特征块（patch）
    2. 记忆库构建：从正常样本中提取特征并构建特征记忆库（Memory Bank）
    3. 核心集采样：通过 coreset 采样算法减少记忆库大小，提高推理效率
    4. 异常检测：对于测试图片，提取其特征并与记忆库中的特征比较
    5. 异常评分：根据最近邻特征的距离计算异常分数，距离越远表示越可能是异常
    6. 异常定位：生成像素级的异常热力图和分割掩码

算法优势：
    - 无需异常样本，仅使用正常样本即可训练
    - 可解释性强，能提供像素级的异常定位
    - 检测精度高，在多个工业检测基准上表现优秀
    - 推理速度快，适合实时检测场景

依赖库：
    - anomalib: 异常检测算法库，提供 Patchcore 等算法的实现
    - torch: PyTorch 深度学习框架
    - OpenCV: 图像处理库
    - NumPy: 数值计算库
"""

import os
import cv2
import torch
import numpy as np
from typing import List, Dict, Any
from anomalib.data import Folder
from anomalib.models import Patchcore
from anomalib.engine import Engine


# 普通模式-Patchcore 异常检测服务模块
class PatchcoreService:
    """Patchcore 无监督异常检测服务类

    封装了 Patchcore 算法的训练和推理流程，提供统一的异常检测接口。
    仅需提供正常样本图片，即可学习正常模式并检测异常。

    检测流程：
        1. 加载正常样本图片和测试样本图片
        2. 使用正常样本训练 Patchcore 模型（构建特征记忆库）
        3. 对每张测试图片进行推理，得到异常分数和分割掩码
        4. 从分割掩码中提取异常区域的边界框
        5. 返回结构化的检测结果

    属性：
        config: 系统配置对象
        logger: 日志记录器对象
        device: 运行设备（"cuda" 或 "cpu"）
    """

    def __init__(self, config, logger=None):
        """初始化 Patchcore 服务

        Args:
            config: 配置对象，需包含以下属性：
                - PATCHCORE_BATCH_SIZE: 批处理大小
                - PATCHCORE_BACKBONE: 骨干网络名称（如 "wide_resnet50_2"）
                - PATCHCORE_NUM_NEIGHBORS: 最近邻数量
                - PATCHCORE_CORESET_SAMPLING_RATIO: 核心集采样比例
            logger: 日志对象
        """
        self.config = config
        self.logger = logger
        # 自动选择运行设备，优先使用 GPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _resize_mask(self, mask, target_size):
        """将异常掩码缩放到目标尺寸

        由于模型输出的掩码尺寸可能与原图不同，需要将其缩放回原图尺寸，
        以便进行后续的边界框提取和可视化。

        使用最近邻插值（INTER_NEAREST）而不是双线性插值，
        因为掩码是二值图像，最近邻插值可以保持边缘的锐利。

        Args:
            mask: 原始掩码图像（numpy 数组）
            target_size: 目标尺寸 (width, height)

        Returns:
            缩放后的掩码图像
        """
        return cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

    def _get_bboxes_from_mask(self, mask, min_area=100):
        """从异常掩码中提取矩形边界框

        对二值掩码进行轮廓检测，找到所有连通的异常区域，
        并为每个区域计算其外接矩形边界框。
        过滤掉面积过小的区域，避免噪声干扰。

        Args:
            mask: 二值异常掩码（0 表示正常，非0 表示异常）
            min_area: 最小面积阈值，小于此面积的区域将被过滤

        Returns:
            边界框列表，每个边界框格式为 [x1, y1, x2, y2]
        """
        bboxes = []
        # 查找所有外轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            # 计算轮廓面积
            area = cv2.contourArea(contour)
            # 过滤掉面积过小的区域
            if area >= min_area:
                # 计算轮廓的最小外接矩形
                x, y, w, h = cv2.boundingRect(contour)
                bboxes.append([float(x), float(y), float(x + w), float(y + h)])
        return bboxes

    def detect(
        self,
        normal_images_dir: str,
        test_images_dir: str,
        threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """执行 Patchcore 异常检测

        这是服务的主方法，执行从训练到推理的完整流程：
        1. 验证输入目录和图片
        2. 使用正常样本训练模型（构建特征记忆库）
        3. 对每张测试图片进行推理
        4. 后处理（缩放掩码、提取边界框）
        5. 返回结构化结果

        Args:
            normal_images_dir: 正常样本图片目录路径
            test_images_dir: 待检测图片目录路径
            threshold: 异常分数阈值，高于此阈值判定为异常

        Returns:
            检测结果列表，每个结果字典包含：
                - filename: 图片文件名
                - original_path: 原始图片路径
                - status: 检测状态（"正常" / "异常"）
                - confidence: 异常置信度（0-1之间）
                - method: 检测方法（"patchcore"）
                - bboxes: 异常区域边界框列表
                - mask: 异常掩码图像（二维列表格式）
        """
        results = []

        # 验证输入目录是否存在
        if not os.path.isdir(normal_images_dir) or not os.path.isdir(test_images_dir):
            if self.logger:
                self.logger.error(
                    f"普通模式-Patchcore检测：目录不存在 - normal={normal_images_dir}, test={test_images_dir}"
                )
            return results

        # 获取正常样本和测试样本的图片文件列表
        normal_files = [
            f
            for f in os.listdir(normal_images_dir)
            if f.endswith((".jpg", ".png", ".jpeg"))
        ]
        test_files = [
            f
            for f in os.listdir(test_images_dir)
            if f.endswith((".jpg", ".png", ".jpeg"))
        ]

        # 验证样本数量
        if not normal_files or not test_files:
            if self.logger:
                self.logger.error(
                    f"普通模式-Patchcore检测：正样本或测试样本为空 - normal={len(normal_files)}, test={len(test_files)}"
                )
            return results

        try:
            if self.logger:
                self.logger.info(
                    f"普通模式-Patchcore检测：开始初始化，正样本数={len(normal_files)}，测试样本数={len(test_files)}"
                )

            # 构建故障检测数据集
            datamodule = Folder(
                name="custom",
                root=normal_images_dir,
                normal_dir=normal_images_dir,
                abnormal_dir=None,  # 无监督模式，不需要异常样本
                mask_dir=None,  # 无监督模式，不需要掩码标签
                train_batch_size=self.config.PATCHCORE_BATCH_SIZE,
                eval_batch_size=self.config.PATCHCORE_BATCH_SIZE,
                seed=self.config.PATCHCORE_SEED,  # 随机种子，保证可复现性
            )
            datamodule.setup()

            if self.logger:
                self.logger.info("普通模式-Patchcore检测：初始化模型")

            # 初始化 Patchcore 模型
            model = Patchcore(
                backbone=self.config.PATCHCORE_BACKBONE,  # 骨干网络
                num_neighbors=self.config.PATCHCORE_NUM_NEIGHBORS,  # 最近邻数量
                coreset_sampling_ratio=self.config.PATCHCORE_CORESET_SAMPLING_RATIO,  # 核心集采样比例
                visualizer=False,  # 禁用内置可视化，使用自定义的后处理
            )

            # 初始化训练引擎
            engine = Engine(
                default_root_dir=self.config.PATCHCORE_TEMP_DIR,  # 临时文件目录
                logger=None,  # 禁用 anomalib 内置日志
            )

            if self.logger:
                self.logger.info("普通模式-Patchcore检测：开始训练特征库")

            # 训练模型（构建特征记忆库）
            # 对于 Patchcore，fit 过程主要是提取正常样本的特征并构建记忆库
            engine.fit(model=model, datamodule=datamodule)
            if self.logger:
                self.logger.info("普通模式-Patchcore检测：训练完成，开始推理")

            # 逐个处理测试图片
            for img_filename in test_files:
                img_path = os.path.join(test_images_dir, img_filename)
                if not os.path.exists(img_path):
                    continue

                # 对单张图片进行推理
                predictions = engine.predict(model=model, data_path=img_path)
                result = predictions[0]

                # 提取异常分数（标量值）
                anomaly_score = result.pred_score[0].item()
                # 提取预测标签（0=正常，1=异常）
                pred_label = result.pred_label[0].item()
                # 提取预测掩码（像素级二值分割结果）
                pred_mask = result.pred_mask[0].cpu().numpy().astype("uint8")

                # 读取原图以获取尺寸信息
                img = cv2.imread(img_path)
                if img is not None:
                    h, w = img.shape[:2]
                    # 将模型输出的掩码缩放回原图尺寸
                    pred_mask = self._resize_mask(pred_mask, (w, h))
                    # 从掩码中提取边界框
                    bboxes = self._get_bboxes_from_mask(pred_mask)
                else:
                    bboxes = []

                # 根据预测标签确定状态
                if pred_label == 1:
                    status = "异常"
                else:
                    status = "正常"

                # 计算置信度：始终使用模型输出的异常分数作为置信度
                max_confidence = anomaly_score

                results.append(
                    {
                        "filename": img_filename,
                        "original_path": img_path,
                        "status": status,
                        "confidence": round(max_confidence, 4),
                        "method": "patchcore",
                        "bboxes": bboxes,
                        "mask": pred_mask.tolist(),  # 转换为列表便于序列化
                    }
                )

                if self.logger:
                    self.logger.info(
                        f"普通模式-Patchcore检测：{img_filename} - {status}，置信度={max_confidence:.4f}"
                    )

            if self.logger:
                self.logger.info(
                    f"普通模式-Patchcore检测：完成，共检测{len(results)}张图片"
                )

        except Exception as e:
            # 记录异常信息
            if self.logger:
                self.logger.error(
                    f"普通模式-Patchcore检测失败: {str(e)}", exc_info=True
                )
            else:
                print(f"普通模式-Patchcore检测失败: {str(e)}")
                import traceback

                traceback.print_exc()

        return results
