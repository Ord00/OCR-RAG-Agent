# TODO понять, нужно ли здесь --no-cache-dir + проанализировать код.
FROM python:3.11-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY app/bot/requirements.txt ./app/bot/
COPY app/youtube/requirements.txt ./app/youtube/
RUN pip install --no-cache-dir -r app/bot/requirements.txt

COPY app/bot/bot.py app/bot/video_menu.py ./app/bot/
COPY app/youtube/*.py ./app/youtube/

CMD ["python", "-m", "app.bot.bot"]
