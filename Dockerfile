FROM python:3.11-slim-bookworm

# Install system dependencies (PortAudio, build tools, ffmpeg)
RUN apt-get update && apt-get install -y --no-install-recommends \
    portaudio19-dev \
    python3-dev \
    build-essential \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip wheel && \
    pip install --no-cache-dir "setuptools<70" && \
    pip install --no-cache-dir -r requirements.txt

# Copy the entire workspace
COPY . .

# Install package in editable mode
RUN pip install --no-cache-dir -e .

# Expose WhisperFlow API & Web Studio port
EXPOSE 8181

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8181/health || exit 1

# Default runtime command (supports dynamic Render $PORT)
CMD ["sh", "-c", "python -m uvicorn whisperflow.fast_server:app --host 0.0.0.0 --port ${PORT:-8181}"]
