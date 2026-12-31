"""Setup script for the WaveNet Low Rate Speech Coding package."""

import setuptools

VERSION = "0.3.0"

with open("README.md", "r", encoding="utf-8") as file_object:
  LONG_DESCRIPTION = file_object.read()

with open("requirements.txt", "r", encoding="utf-8") as file_object:
  INSTALL_REQUIRES = [
      line.strip()
      for line in file_object
      if line.strip() and not line.strip().startswith("#")
  ]

setuptools.setup(
    name="wavenet-coding",
    version=VERSION,
    author="Quan Wang",
    author_email="quanw@google.com",
    description="WaveNet Based Low Rate Speech Coding (Parametric & Waveform)",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url="https://github.com/wq2012/wavenet_coding",
    packages=setuptools.find_packages(
        include=["wavenet_coding", "wavenet_coding.*"]
    ),
    entry_points={
        "console_scripts": [
            "wavenet-coding-infer=wavenet_coding.cli:infer_main",
        ],
    },
    extras_require={
        "eval": ["pesq>=0.0.4", "pystoi>=0.4.1"],
        "dev": [
            "pesq>=0.0.4",
            "pystoi>=0.4.1",
            "flake8",
            "coverage",
            "matplotlib",
            "pdoc",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=INSTALL_REQUIRES,
)
