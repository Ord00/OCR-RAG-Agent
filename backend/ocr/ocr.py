# Выбирает кадры видео через OpenCV и извлекает из них текст с таймкодами через EasyOCR.

import cv2
import easyocr
import numpy as np
from dataclasses import dataclass
from typing import List

from backend.config import SAMPLE_INTERVAL_SEC, MIN_CONFIDENCE, DEDUP_THRESHOLD

@dataclass
class OcrChunk:
    text: str
    timecode: str  # "MM:SS"
    start_sec: float
    confidence: float


"""Распознаёт текст на кадрах видео с заданным интервалом.
Для каждого выбранного кадра объединяет уверенно распознанные надписи.
Сравнивает полученный текст с последним сохранённым фрагментом, чтобы
одна и та же надпись не записывалась при каждом чтении кадра.

sample_interval_sec: интервал между проверяемыми кадрами в секундах.
min_confidence: минимальная уверенность для отдельной надписи.
dedup_threshold: порог сходства с предыдущим сохранённым текстом.
"""
def extract_text_from_video(
        video_path: str,
        ocr_reader: easyocr.Reader,
        sample_interval_sec: float = SAMPLE_INTERVAL_SEC,
        min_confidence: float = MIN_CONFIDENCE,
        dedup_threshold: float = DEDUP_THRESHOLD,
) -> List[OcrChunk]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    chunks: List[OcrChunk] = []
    last_saved_text = ""

    # Шаг в кадрах, соответствующий sample_interval_sec
    frame_step = max(1, int(fps * sample_interval_sec))
    current_frame = 0

    while current_frame < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        ret, frame = cap.read()
        if not ret:
            break

        # EasyOCR ожидает RGB, OpenCV даёт BGR
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # readtext возвращает список кортежей: (bbox, text, confidence)
        results = ocr_reader.readtext(rgb_frame)

        # Собираем весь текст с кадра, отфильтровав по уверенности
        frame_texts = []
        frame_confidences = []
        for (bbox, text, conf) in results:
            if conf >= min_confidence and text.strip():
                frame_texts.append(text.strip())
                frame_confidences.append(conf)

        if frame_texts:
            combined_text = " ".join(frame_texts)
            avg_conf = sum(frame_confidences) / len(frame_confidences)

            # Дедупликация: если текст очень похож на предыдущий сохранённый — пропускаем
            if not _is_duplicate(combined_text, last_saved_text, dedup_threshold):
                time_sec = current_frame / fps
                timecode = _format_timecode(time_sec)
                chunks.append(OcrChunk(
                    text=combined_text,
                    timecode=timecode,
                    start_sec=time_sec,
                    confidence=avg_conf,
                ))
                last_saved_text = combined_text

        current_frame += frame_step

    cap.release()
    return chunks

"""Проверяет, повторяет ли кадр последнюю сохранённую надпись."""
def _is_duplicate(new_text: str, last_text: str, threshold: float) -> bool:
    if not last_text:
        return False

    a = " ".join(new_text.lower().split())
    b = " ".join(last_text.lower().split())
    if a == b:
        return True

    if a in b or b in a:
        return True

    import difflib
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    return ratio >= threshold


"""Форматирует целую часть секунд как минуты и секунды в виде MM:SS."""
def _format_timecode(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"