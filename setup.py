from setuptools import find_packages, setup

setup(
    name="dr-anatomical-attention",
    version="0.2.0",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.12",
)
