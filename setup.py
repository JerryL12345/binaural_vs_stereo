"""
空间音频感知建模系统安装配置
Spatial Audio Perceptual Modeling System Setup Configuration
"""

from setuptools import setup, find_packages
import os

# 读取 README 作为长描述
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# 读取依赖
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="spatial-audio-perceptual-modeling",
    version="1.0.0",
    author="Jiarui Liang",
    author_email="",
    description="空间音频感知建模系统 - 用于分析双耳渲染与立体声渲染的感知差异",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/JerryL12345/binaural_vs_stereo",
    packages=find_packages(),
    py_modules=[
        "davidson_bt_model",
        "audio_features",
        "perceptual_mlp",
        "visualization",
        "main_pipeline",
        "generate_figures"
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "spatial-audio-pipeline=main_pipeline:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
    keywords=[
        "spatial audio",
        "binaural rendering",
        "perceptual modeling",
        "Bradley-Terry model",
        "audio features",
        "machine learning",
        "psychoacoustics"
    ],
)
