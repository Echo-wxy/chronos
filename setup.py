"""Chronos — Causal inference framework for control algorithm improvement."""
from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).parent
LONG_DESC = (ROOT / "README.md").read_text(encoding="utf-8")
REQS = [
    line.strip()
    for line in (ROOT / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="chronos-framework",
    version="0.1.0",
    description=(
        "A causal inference framework for quantifying and guiding control "
        "algorithm improvement in complex computing systems."
    ),
    long_description=LONG_DESC,
    long_description_content_type="text/markdown",
    author="Chronos authors",
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(exclude=("tests", "experiments", "examples")),
    install_requires=REQS,
    extras_require={
        "geometric": ["torch-geometric>=2.5"],
        "dev": ["pytest>=7.4", "pytest-cov>=4.1", "ruff>=0.4"],
    },
    entry_points={
        "console_scripts": [
            "chronos=chronos.cli:app",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
