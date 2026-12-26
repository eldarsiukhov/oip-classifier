FROM python:3.11-slim-bookworm
LABEL org.opencontainers.image.source="https://github.com/eldarsiukhov/oip-classifier" \
      org.opencontainers.image.description="MNIST-12 on CPU, Open Inference Protocol v2 (HTTP)"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PORT=8080 WEB_CONCURRENCY=4
WORKDIR /srv
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --no-compile --only-binary=:all: -r requirements.txt \
    && python -m pip check
COPY model/ model/
COPY app.py .
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=4s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/v2/health/ready',timeout=3)"
CMD ["sh", "-c", "exec python -m uvicorn app:app --host 0.0.0.0 --port \"$PORT\" --workers \"$WEB_CONCURRENCY\" --no-access-log"]
