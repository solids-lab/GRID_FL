# Single image for both the GridFed-X server and DER client containers.
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY flower/ ./flower/
COPY config.yaml ./config.yaml

ENV PYTHONUNBUFFERED=1
WORKDIR /app/flower
