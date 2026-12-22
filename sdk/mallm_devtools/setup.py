# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Legacy pip (<=21.x) editable-install shim matching pyproject.toml."""

from setuptools import find_packages, setup

setup(
    name="mallm-devtools",
    version="2.1.0",
    description="Zero-dependency, model-agnostic inference engineering & anti-reward-hacking SDK",
    python_requires=">=3.9",
    packages=find_packages(include=["mallm_devtools*"]),
    install_requires=[],
    entry_points={
        "console_scripts": [
            "mallm=mallm_devtools:main",
            "mallm-devtools=mallm_devtools:main",
        ]
    },
)
