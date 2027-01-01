"""
tts_output.py
생성된 문장을 음성으로 출력합니다.
온라인: gTTS (Google TTS) — 문장이 Google로 전송된다
오프라인 fallback: pyttsx3
"""

import os
import tempfile
import threading
from config.settings import TTS_LANGUAGE, TTS_OFFLINE_MODE

OUTPUT_PATH = os.path.join(tempfile.gettempdir(), "ksl_output.mp3")


class TTSOutput:
    def __init__(self):
        self._lock = threading.Lock()
        self._pygame_initialized = False
        self._offline_engine = None
        self._engine_type = "pyttsx3" if TTS_OFFLINE_MODE else "gtts"

    def speak(self, text):
        """비동기로 음성 출력 (인식 루프 블로킹 방지)."""
        thread = threading.Thread(target=self._speak_sync, args=(text,), daemon=True)
        thread.start()

    def _speak_sync(self, text):
        with self._lock:
            if self._engine_type == "gtts":
                self._speak_gtts(text)
            else:
                self._speak_pyttsx3(text)

    def _speak_gtts(self, text):
        try:
            from gtts import gTTS
            import pygame

            if not self._pygame_initialized:
                pygame.mixer.init()
                self._pygame_initialized = True

            tts = gTTS(text=text, lang=TTS_LANGUAGE)
            tts.save(OUTPUT_PATH)

            pygame.mixer.music.load(OUTPUT_PATH)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)

        except Exception as e:
            print(f"[TTS] gTTS error: {e}, falling back to pyttsx3")
            self._speak_pyttsx3(text)

    def _speak_pyttsx3(self, text):
        # 음성 엔진이 없는 환경에서도 문장 출력(LCD·콘솔)은 계속되도록 오류를 알리고 넘어간다.
        try:
            if self._offline_engine is None:  # 엔진은 1회만 생성
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty('rate', 150)
                self._offline_engine = engine
            self._offline_engine.say(text)
            self._offline_engine.runAndWait()
        except Exception as e:
            print(f"[TTS] pyttsx3 error: {e} — 음성 없이 계속합니다")
