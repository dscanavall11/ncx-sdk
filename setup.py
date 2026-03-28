from setuptools import setup, find_packages

setup(
    name="ncx-sdk",
    version="0.1.0",
    author="David Stiven Canaval",
    description="Non-Commutative Accelerated Computing — quantum-class speedups on classical hardware",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/dscanavall/ncx-computing",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21",
        "scipy>=1.7",
    ],
    extras_require={
        "full": ["stim>=1.12", "clifford>=1.4", "matplotlib>=3.5"],
        "dev": ["pytest>=7.0", "pytest-benchmark"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
    ],
)
