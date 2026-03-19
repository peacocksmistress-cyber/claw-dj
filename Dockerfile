FROM python:3.11-slim

# ffmpeg + ffprobe + libs do OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy opencv-python-headless

WORKDIR /app
COPY claw_dj.py .
COPY tracks/ tracks/

CMD ["python", "-u", "claw_dj.py"]
