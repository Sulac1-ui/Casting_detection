FROM python:3.11-slim

# Keep Python logs unbuffered in docker logs and disable file logging inside the container
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LOG_TO_FILE=false

WORKDIR /app

# 1. Install third-party dependencies first for Docker layer caching
#    (strip "-e ." so TensorFlow doesn't reinstall every time src/ or app/ changes)
COPY requirements.txt pyproject.toml ./
RUN grep -v '^-e \.' requirements.txt > requirements-docker.txt && \
    pip install --no-cache-dir -r requirements-docker.txt && \
    rm requirements-docker.txt

# 2. Copy application code and model artifact, then install local package
COPY src/ ./src/
COPY app/ ./app/
COPY artifacts/ ./artifacts/
RUN pip install --no-cache-dir --no-deps .

# 3. Run as a non-root user for production security
RUN adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# 4. Bind to Render's dynamic $PORT (defaults to 8000 locally)

# CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

# 4. Built-in health probe using Python's stdlib (no curl needed in slim image)
# This is for Docker, when you have to run these files locally you need this but when you use in render it's already built in so you don't need to run this command. 
# You can just use the health endpoint in the render dashboard.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
