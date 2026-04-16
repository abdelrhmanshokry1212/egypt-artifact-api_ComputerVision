# Dockerfile for Hugging Face Spaces
# Egyptian Artifact Recognition API

FROM python:3.11-slim

# HF Spaces requires the app to run on port 7860
ENV PORT=7860

# Set working directory
WORKDIR /app

# Install system dependencies needed by OpenCV & albumentations
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Hugging Face Spaces runs as a non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Start the FastAPI server on port 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
