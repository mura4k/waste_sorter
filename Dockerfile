FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WASTE_SORTER_CHECKPOINT=/models/m1.pt \
    WASTE_SORTER_TORCH_THREADS=2

WORKDIR /app

RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.8.0 torchvision==0.23.0
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir ".[serve]"

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/readyz', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "waste_sorter.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
