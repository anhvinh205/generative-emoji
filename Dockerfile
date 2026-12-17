FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
COPY requirements-ai.txt requirements-demo.txt ./
RUN pip install --no-cache-dir -r requirements-demo.txt
COPY demo.py engine.py ./
ENV GRADIO_SERVER_NAME=0.0.0.0
CMD ["python", "demo.py"]
