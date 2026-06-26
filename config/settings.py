#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
环境配置管理模块

提供不同运行环境下的配置类，包括开发环境和生产环境。
通过环境变量或指定参数可以选择不同的配置，实现应用在不同环境下的灵活部署。

主要功能：
- 定义开发环境配置类 DevelopmentConfig
- 定义生产环境配置类 ProductionConfig
- 提供配置映射字典 config_map，用于快速查找对应环境的配置类
- 提供 get_config 函数，根据环境名称获取配置实例
"""

from .base import BaseConfig


class DevelopmentConfig(BaseConfig):
    """
    开发环境配置类。

    继承自 BaseConfig，针对开发场景进行配置调整。
    主要特点：
    - 开启调试模式（DEBUG=True），方便开发调试
    - 监听所有网络接口，便于局域网内访问测试
    - 使用 5000 端口，是 Flask 应用的标准开发端口

    适用于本地开发、功能测试、联调等场景。
    """

    DEBUG = True
    """
    调试模式开关。
    开发环境设置为 True，开启调试模式，代码变更自动重载，错误时显示详细调试信息。
    """

    HOST = "0.0.0.0"
    """
    应用监听地址。
    开发环境设置为 "0.0.0.0"，监听所有网络接口，方便团队成员访问测试。
    """

    PORT = 5000
    """
    应用监听端口。
    开发环境使用 5000 端口，这是 Flask 应用的标准默认端口。
    """


class ProductionConfig(BaseConfig):
    """
    生产环境配置类。

    继承自 BaseConfig，针对生产环境进行安全和性能优化配置。
    主要特点：
    - 关闭调试模式（DEBUG=False），避免敏感信息泄露
    - 监听所有网络接口，通过反向代理（如 Nginx）对外提供服务
    - 使用 5000 端口，与开发环境保持一致，便于配置管理

    适用于正式上线部署、生产环境运行等场景。
    """

    DEBUG = False
    """
    调试模式开关。
    生产环境必须设置为 False，关闭调试模式，防止敏感信息泄露和安全风险。
    """

    HOST = "0.0.0.0"
    """
    应用监听地址。
    生产环境设置为 "0.0.0.0"，通常配合 Nginx 等反向代理使用，
    由反向代理处理外部请求并转发到应用。
    """

    PORT = 5000
    """
    应用监听端口。
    生产环境使用 5000 端口，与开发环境保持一致。
    实际对外服务通常通过反向代理的 80 或 443 端口。
    """


# 配置映射
config_map = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
"""
环境名称与配置类的映射字典。

键为环境名称字符串，值为对应的配置类。
支持的环境：
- "development": 开发环境配置
- "production": 生产环境配置
- "default": 默认配置，指向开发环境配置

当传入的环境名称不存在时，默认使用开发环境配置。
"""


def get_config(env: str = "default") -> BaseConfig:
    """
    根据环境名称获取配置实例。

    这是配置模块的主要对外接口，通过传入环境名称字符串，
    返回对应环境的配置对象实例。如果环境名称不存在，
    默认返回开发环境配置实例。

    Args:
        env: 环境名称，可选值为 "development"、"production"、"default"。
             默认值为 "default"，即使用开发环境配置。

    Returns:
        BaseConfig: 对应环境的配置实例，类型为 BaseConfig 的子类实例。

    Example:
        >>> config = get_config("production")
        >>> print(config.DEBUG)
        False
        >>> config = get_config()  # 使用默认配置
        >>> print(config.DEBUG)
        True
    """
    config_class = config_map.get(env, DevelopmentConfig)
    """
    从配置映射中获取对应环境的配置类。
    如果环境名称不存在，则默认使用 DevelopmentConfig。
    """
    return config_class()
    """
    返回配置类的实例。
    通过调用配置类的构造函数创建配置对象，
    构造函数中会完成路径初始化等工作。
    """
