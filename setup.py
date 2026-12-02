from setuptools import setup, find_packages

setup(
    name="uni_sight",
    version="0.1.0",
    description="Uni-Sight: An E2E Vision-Language-Action System Unifying Multi-View Alignment and Multi-Modal Fusion (ACM MM 2025)",
    packages=find_packages(include=["uni_sight", "uni_sight.*"]),
    python_requires=">=3.10",
)
