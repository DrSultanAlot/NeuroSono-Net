FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

LABEL maintainer="NeuroSono-Net Authors"
LABEL description="NeuroSono-Net reproducibility container"

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Install package
RUN pip install -e .

# Default: run full experiment
CMD ["python", "scripts/run_experiment.py", "--config", "config/config.yaml"]
