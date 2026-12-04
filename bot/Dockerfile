FROM python:3.11-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
COPY youtube/requirements.txt ./youtube/
RUN pip install --no-cache-dir -r requirements.txt

COPY youtube/*.py ./youtube/
COPY *.py ./

CMD ["python", "-m", "bot"]
