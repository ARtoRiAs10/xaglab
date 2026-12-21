"""Build script for the xaglab GF(2) C++ core (pybind11)."""
from setuptools import setup, Extension, find_packages

try:
    import pybind11
    pybind_inc = pybind11.get_include()
except Exception:  # pragma: no cover - pybind11 is a build dependency
    pybind_inc = ""

ext_modules = [
    Extension(
        "xaglab._gf2_core",
        sources=["cpp/gf2_core.cpp"],
        include_dirs=[pybind_inc],
        language="c++",
        extra_compile_args=["-O3", "-std=c++17", "-Wall", "-march=native"],
    ),
]

setup(
    name="xaglab",
    version="0.1.0",
    description="XAG loader-compiler toolkit for the VQCC dfthcsos task",
    packages=find_packages(exclude=("tests*", "docs*", "bench*")),
    ext_modules=ext_modules,
    python_requires=">=3.10",
    # install_requires / extras are defined in pyproject.toml [project]
    extras_require={
        "dev": ["pytest"],
        "sat": ["pysat"],
    },
    entry_points={
        "console_scripts": ["xaglab=xaglab.cli:main"],
    },
)
