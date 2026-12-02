
FROM python:3.11-slim

WORKDIR /app

# System dependencies for OpenCV and computer vision
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python -m pip install --upgrade pip

# Copy original requirements
COPY backend/requirements.txt ./requirements.txt

# Check whether the required PyTorch versions exist
RUN python -m pip index versions torch \
    --index-url https://download.pytorch.org/whl/cpu

# Install CPU-only PyTorch using the specified versions
RUN pip install --no-cache-dir \
    torch==2.15.0+cpu \
    torchvision==0.29.2+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Create a temporary requirements file without PyTorch
# Original requirements.txt remains unchanged
RUN sed -E '/^[[:space:]]*(torch|torchvision)==/Id' \
    requirements.txt > requirements-docker.txt

# Install remaining dependencies
RUN pip install \
    --no-cache-dir \
    --retries 10 \
    --timeout 120 \
    --resume-retries 10 \
    -r requirements-docker.txt

# Pre-cache YOLOv8 and MegaDescriptor weights
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && \
    python -c "import timm; timm.create_model('hf-hub:BVRA/MegaDescriptor-T-224', num_classes=0, pretrained=True)"

# Copy application
COPY backend/ ./backend/
COPY frontend/ ./frontend/

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
