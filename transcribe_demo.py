#! python3
import argparse
import os
import numpy as np
import speech_recognition as sr
import whisper
import torch

from datetime import datetime, timedelta
from queue import Queue
from time import sleep
from sys import platform


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="small",
        help="Model to use",
        choices=["tiny", "base", "small", "medium", "large"],
    )
    parser.add_argument(
        "--energy_threshold",
        default=1000,
        help="Energy level for mic to detect.",
        type=int,
    )
    parser.add_argument(
        "--record_timeout",
        default=2,
        help="How real time the recording is in seconds.",
        type=float,
    )
    parser.add_argument(
        "--phrase_timeout",
        default=3,
        help="How much empty space between recordings before we consider it a new line.",
        type=float,
    )

    if "linux" in platform:
        parser.add_argument(
            "--default_microphone",
            default="pulse",
            help="Default microphone name for SpeechRecognition. Run with 'list' to view available microphones.",
            type=str,
        )

    args = parser.parse_args()

    phrase_time = None
    data_queue = Queue()
    phrase_bytes = bytes()

    recorder = sr.Recognizer()
    recorder.energy_threshold = args.energy_threshold
    recorder.dynamic_energy_threshold = False

    if "linux" in platform:
        mic_name = args.default_microphone
        if not mic_name or mic_name == "list":
            print("Available microphone devices are:")
            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                print(f'Microphone with name "{name}" found')
            return
        else:
            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                if mic_name in name:
                    source = sr.Microphone(sample_rate=16000, device_index=index)
                    break
    else:
        source = sr.Microphone(sample_rate=16000)

    # 한국어 처리를 위해 영어 전용(.en) 모델을 쓰지 않고 다국어 모델 사용
    audio_model = whisper.load_model(args.model)

    record_timeout = args.record_timeout
    phrase_timeout = args.phrase_timeout

    transcription = [{"ko": "", "en": ""}]

    with source:
        recorder.adjust_for_ambient_noise(source)

    def record_callback(_, audio: sr.AudioData) -> None:
        data = audio.get_raw_data()
        data_queue.put(data)

    recorder.listen_in_background(
        source,
        record_callback,
        phrase_time_limit=record_timeout,
    )

    print("모델 로드 완료.")
    print("한국어로 말하면 '원문 + 영어 번역'을 출력합니다.\n")

    while True:
        try:
            now = datetime.utcnow()

            if not data_queue.empty():
                phrase_complete = False

                if phrase_time and now - phrase_time > timedelta(seconds=phrase_timeout):
                    phrase_bytes = bytes()
                    phrase_complete = True

                phrase_time = now

                audio_data = b"".join(data_queue.queue)
                data_queue.queue.clear()

                phrase_bytes += audio_data
                audio_np = np.frombuffer(phrase_bytes, dtype=np.int16).astype(np.float32) / 32768.0

                # 1) 한국어 원문 전사
                result_ko = audio_model.transcribe(
                    audio_np,
                    fp16=torch.cuda.is_available(),
                    language="ko",
                    task="transcribe",
                )
                text_ko = result_ko["text"].strip()

                # 2) 영어 번역
                result_en = audio_model.transcribe(
                    audio_np,
                    fp16=torch.cuda.is_available(),
                    language="ko",
                    task="translate",
                )
                text_en = result_en["text"].strip()

                if phrase_complete:
                    transcription.append({"ko": text_ko, "en": text_en})
                else:
                    transcription[-1] = {"ko": text_ko, "en": text_en}

                os.system("cls" if os.name == "nt" else "clear")
                print("실시간 전사 + 번역\n")
                for item in transcription:
                    if item["ko"] or item["en"]:
                        print(f"원문: {item['ko']}")
                        print(f"영문: {item['en']}")
                        print("-" * 50)

                print("", end="", flush=True)
            else:
                sleep(0.25)

        except KeyboardInterrupt:
            break

    print("\n최종 결과:\n")
    for item in transcription:
        if item["ko"] or item["en"]:
            print(f"원문: {item['ko']}")
            print(f"영문: {item['en']}")
            print("-" * 50)


if __name__ == "__main__":
    main()