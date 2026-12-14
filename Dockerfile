FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 documind
COPY requirements.txt .
RUN pip install -r requirements.txt && pip check
COPY . .
RUN mkdir -p /app/data /app/model-cache && chown -R documind:documind /app/data /app/model-cache
USER documind
ENV HF_HOME=/app/model-cache
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
