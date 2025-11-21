FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data_generation ./data_generation
COPY model_artifacts ./model_artifacts
COPY test_files ./test_files
COPY README.md one_pager.pdf ./

ENTRYPOINT ["python", "src/inference.py"]
