import asyncio
import base64
import os
from io import BytesIO
from dotenv import load_dotenv
import sounddevice as sd
import numpy as np
from pydub import AudioSegment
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
CHUNK_DURATION = 0.5  # seconds per chunk
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

# Silence detection settings
SILENCE_THRESHOLD = 500  # Adjust based on your mic sensitivity
SILENCE_DURATION = 1.5   # Seconds of silence before auto-commit

# TTS settings
TTS_VOICE_ID = "pNInz6obpgDQGcFmaJgB"  # Adam pre-made voice
TTS_MODEL_ID = "eleven_multilingual_v2"


class SpeechToSpeech:
    def __init__(self):
        self.elevenlabs = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
        self.audio_queue = asyncio.Queue()
        self.stop_event = asyncio.Event()
        self.is_playing = False
        self.connection = None
        self.silence_start = None
        self.has_speech = False

    def text_to_speech_stream(self, text: str) -> BytesIO:
        """Convert text to speech and return audio stream"""
        response = self.elevenlabs.text_to_speech.convert(
            voice_id=TTS_VOICE_ID,
            output_format="mp3_22050_32",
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

        audio_stream = BytesIO()
        for chunk in response:
            if chunk:
                audio_stream.write(chunk)
        audio_stream.seek(0)
        return audio_stream

    def play_audio(self, audio_stream: BytesIO):
        """Play audio from BytesIO stream"""
        self.is_playing = True
        try:
            # Load MP3 and convert to playable format
            audio = AudioSegment.from_mp3(audio_stream)
            audio = audio.set_channels(1).set_frame_rate(22050)
            
            # Convert to numpy array
            samples = np.array(audio.get_array_of_samples(), dtype=np.int16)
            samples_float = samples.astype(np.float32) / 32767.0
            
            # Play audio (blocking)
            sd.play(samples_float, samplerate=22050)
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
        
        # Run TTS and playback in thread pool to not block
        loop = asyncio.get_event_loop()
        audio_stream = await loop.run_in_executor(
            None, self.text_to_speech_stream, text
        )
        await loop.run_in_executor(None, self.play_audio, audio_stream)
        
        print("\n🎤 Listening... (speak, then pause to hear response)\n")

    async def send_audio(self):
        """Send audio chunks from microphone to ElevenLabs STT"""
        try:
            while not self.stop_event.is_set():
                # Don't send audio while playing TTS
                if self.is_playing:
                    await asyncio.sleep(0.1)
                    # Clear any queued audio during playback
                    while not self.audio_queue.empty():
                        try:
                            self.audio_queue.get_nowait()
                        except:
                            break
                    continue

                try:
                    chunk = await asyncio.wait_for(self.audio_queue.get(), timeout=0.1)
                    
                    # Silence detection
                    audio_array = np.frombuffer(chunk, dtype=np.int16)
                    audio_level = np.abs(audio_array).mean()
                    
                    if audio_level < SILENCE_THRESHOLD:
                        # Silence detected
                        if self.silence_start is None:
                            self.silence_start = asyncio.get_event_loop().time()
                        elif (self.has_speech and 
                              asyncio.get_event_loop().time() - self.silence_start > SILENCE_DURATION):
                            # Enough silence after speech - commit
                            print("\n⏸️  Silence detected, processing...")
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
                    continue
                    
        except Exception as e:
            print(f"\n❌ Error sending audio: {e}")
            self.stop_event.set()

    def audio_callback(self, indata, frames, time, status):
        """Microphone callback - runs in separate thread"""
        if status:
            print(f"\n⚠️ Audio status: {status}")
        if not self.is_playing:
            # Convert float32 to int16 PCM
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
            )
        )

        # Event handlers
        def on_session_started(data):
            print(f"✅ Session started")
            print("\n🎤 Listening... (speak, then pause to hear response)")
            print(f"   Silence threshold: {SILENCE_THRESHOLD}")
            print(f"   Silence duration: {SILENCE_DURATION}s\n")

        def on_partial_transcript(data):
            transcript = data.get('text', '')
            if transcript and not self.is_playing:
                print(f"\r📝 Partial: {transcript}          ", end='', flush=True)

        def on_committed_transcript(data):
            transcript = data.get('text', '')
            if transcript:
                print(f"\n✅ Final: {transcript}")
                # Speak the transcribed text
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
            # Start microphone stream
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