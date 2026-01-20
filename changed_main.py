import asyncio
import base64
import os
from dotenv import load_dotenv
import sounddevice as sd
import numpy as np
from elevenlabs import (
    AudioFormat,
    CommitStrategy,
    ElevenLabs,
    RealtimeEvents,
    RealtimeAudioOptions,
    VoiceSettings,
)

load_dotenv()

# Audio settings
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.25  # Shorter chunks = faster detection
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

# Silence detection settings
SILENCE_THRESHOLD = 300  # Lowered for better detection
SILENCE_DURATION = 1   # Faster response after silence

# TTS settings
TTS_VOICE_ID = "pNInz6obpgDQGcFmaJgB"
TTS_MODEL_ID = "eleven_multilingual_v2"
TTS_SAMPLE_RATE = 22050


class SpeechToSpeech:
    def __init__(self):
        self.elevenlabs = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
        self.audio_queue = asyncio.Queue()
        self.stop_event = asyncio.Event()
        self.is_playing = False
        self.connection = None
        self.silence_start = None
        self.has_speech = False
        self.is_committing = False  # Prevent double commits
        self.current_transcript = ""  # Track current transcript

    def text_to_speech_pcm(self, text: str) -> bytes:
        """Convert text to speech and return PCM audio bytes"""
        response = self.elevenlabs.text_to_speech.convert(
            voice_id=TTS_VOICE_ID,
            output_format="pcm_22050",
            text=text,
            model_id=TTS_MODEL_ID,
            voice_settings=VoiceSettings(
                stability=0.5,
                similarity_boost=1.0,
                style=0.0,
                use_speaker_boost=True,
                speed=1.0,
            ),
        )

        audio_data = b""
        for chunk in response:
            if chunk:
                audio_data += chunk
        return audio_data

    def play_audio(self, audio_data: bytes):
        """Play PCM audio directly"""
        self.is_playing = True
        try:
            samples = np.frombuffer(audio_data, dtype=np.int16)
            samples_float = samples.astype(np.float32) / 32767.0
            sd.play(samples_float, samplerate=TTS_SAMPLE_RATE)
            sd.wait()
        except Exception as e:
            print(f"\n❌ Error playing audio: {e}")
        finally:
            self.is_playing = False

    async def process_and_speak(self, text: str):
        """Convert transcribed text to speech and play it"""
        if not text.strip():
            return

        print(f"\n🔊 Speaking: \"{text}\"")

        loop = asyncio.get_event_loop()
        audio_data = await loop.run_in_executor(
            None, self.text_to_speech_pcm, text
        )
        await loop.run_in_executor(None, self.play_audio, audio_data)

        print("\n🎤 Listening...\n")

    async def send_audio(self):
        """Send audio chunks from microphone to ElevenLabs STT"""
        try:
            while not self.stop_event.is_set():
                if self.is_playing:
                    await asyncio.sleep(0.1)
                    # Clear queue while playing
                    while not self.audio_queue.empty():
                        try:
                            self.audio_queue.get_nowait()
                        except:
                            break
                    # Reset state after playback
                    self.silence_start = None
                    self.has_speech = False
                    self.is_committing = False
                    self.current_transcript = ""
                    continue

                try:
                    chunk = await asyncio.wait_for(self.audio_queue.get(), timeout=0.1)

                    # Silence detection
                    audio_array = np.frombuffer(chunk, dtype=np.int16)
                    audio_level = np.abs(audio_array).mean()

                    current_time = asyncio.get_event_loop().time()

                    if audio_level < SILENCE_THRESHOLD:
                        # Silence detected
                        if self.silence_start is None:
                            self.silence_start = current_time
                        
                        silence_elapsed = current_time - self.silence_start
                        
                        # Debug: show silence duration
                        if self.has_speech and silence_elapsed > 0.3:
                            print(f"\r⏳ Silence: {silence_elapsed:.1f}s", end='', flush=True)
                        
                        # Commit after enough silence (only if we have speech and transcript)
                        if (self.has_speech and 
                            self.current_transcript and
                            silence_elapsed > SILENCE_DURATION and 
                            not self.is_committing):
                            print("\n⏸️  Committing...")
                            self.is_committing = True
                            await self.connection.commit()
                            self.silence_start = None
                            self.has_speech = False
                    else:
                        # Speech detected
                        self.silence_start = None
                        self.has_speech = True

                    # Send chunk to STT
                    chunk_base64 = base64.b64encode(chunk).decode('utf-8')
                    await self.connection.send({
                        "audio_base_64": chunk_base64,
                        "sample_rate": SAMPLE_RATE
                    })

                except asyncio.TimeoutError:
                    # Check for silence timeout even without new audio
                    if (self.has_speech and 
                        self.current_transcript and
                        self.silence_start and 
                        not self.is_committing):
                        current_time = asyncio.get_event_loop().time()
                        if current_time - self.silence_start > SILENCE_DURATION:
                            print("\n⏸️  Committing (timeout)...")
                            self.is_committing = True
                            await self.connection.commit()
                            self.silence_start = None
                            self.has_speech = False
                    continue

        except Exception as e:
            print(f"\n❌ Error sending audio: {e}")
            self.stop_event.set()

    def audio_callback(self, indata, frames, time, status):
        """Microphone callback"""
        if status:
            print(f"\n⚠️ Audio status: {status}")
        if not self.is_playing:
            audio_int16 = (indata[:, 0] * 32767).astype(np.int16)
            try:
                self.audio_queue.put_nowait(audio_int16.tobytes())
            except:
                pass

    async def run(self):
        """Main run loop"""
        print("🚀 Initializing Speech-to-Speech...")

        self.connection = await self.elevenlabs.speech_to_text.realtime.connect(
            RealtimeAudioOptions(
                model_id="scribe_v2_realtime",
                audio_format=AudioFormat.PCM_16000,
                sample_rate=SAMPLE_RATE,
                commit_strategy=CommitStrategy.MANUAL,
                include_timestamps=True,
                language_code="en"
            )
        )

        def on_session_started(data):
            print(f"✅ Session started")
            print(f"\n🎤 Listening... (say something, then pause {SILENCE_DURATION}s)\n")

        def on_partial_transcript(data):
            transcript = data.get('text', '')
            if transcript and not self.is_playing:
                self.current_transcript = transcript
                print(f"\r📝 You: {transcript}                    ", end='', flush=True)

        def on_committed_transcript(data):
            transcript = data.get('text', '')
            if transcript:
                print(f"\n✅ Final: \"{transcript}\"")
                self.current_transcript = ""
                self.is_committing = False
                asyncio.create_task(self.process_and_speak(transcript))

        def on_error(error):
            print(f"\n❌ Error: {error}")
            self.stop_event.set()

        def on_close():
            print("\n👋 Connection closed")
            self.stop_event.set()

        self.connection.on(RealtimeEvents.SESSION_STARTED, on_session_started)
        self.connection.on(RealtimeEvents.PARTIAL_TRANSCRIPT, on_partial_transcript)
        self.connection.on(RealtimeEvents.COMMITTED_TRANSCRIPT, on_committed_transcript)
        self.connection.on(RealtimeEvents.ERROR, on_error)
        self.connection.on(RealtimeEvents.CLOSE, on_close)

        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype=np.float32,
                blocksize=CHUNK_SIZE,
                callback=self.audio_callback
            )

            with stream:
                sender_task = asyncio.create_task(self.send_audio())
                await self.stop_event.wait()

        except KeyboardInterrupt:
            print("\n\n🛑 Stopping...")
        finally:
            self.stop_event.set()
            await self.connection.close()


async def main():
    app = SpeechToSpeech()
    await app.run()


if __name__ == "__main__":
    asyncio.run(main())
