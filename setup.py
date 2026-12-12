from setuptools import setup, find_packages

setup(
    name="neurosononet",
    version="1.0.0",
    description="NeuroSono-Net: Federated Learning for Neonatal Brain Ultrasound Diagnosis",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=1.13.0",
        "torchvision>=0.14.0",
        "numpy>=1.23.0",
        "scikit-learn>=1.2.0",
        "opencv-python>=4.6.0",
        "Pillow>=9.3.0",
        "PyYAML>=6.0",
        "scipy>=1.9.0",
        "matplotlib>=3.6.0",
        "seaborn>=0.12.0",
        "tqdm>=4.64.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
