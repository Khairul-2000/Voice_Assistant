import asyncio
import base64
import os
from dotenv import load_dotenv
import sounddevice as sd
import numpy as np
from elevenlabs import AudioFormat, CommitStrategy, ElevenLabs, RealtimeEvents, RealtimeAudioOptions

load_dotenv()

SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5  # seconds per chunk
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

async def main():
    elevenlabs = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    
    # Queue to pass audio from callback to async sender
    audio_queue = asyncio.Queue()
    stop_event = asyncio.Event()

    connection = await elevenlabs.speech_to_text.realtime.connect(RealtimeAudioOptions(
        model_id="scribe_v2_realtime",
        audio_format=AudioFormat.PCM_16000,
        sample_rate=SAMPLE_RATE,
        commit_strategy=CommitStrategy.MANUAL,
        include_timestamps=True,
        language_code="en"
    ))

    def on_session_started(data):
        print(f"Session started: {data}")
        print("\n🎤 Listening... Press Ctrl+C to stop.\n")

    def on_partial_transcript(data):
        transcript = data.get('text', '')
        if transcript:
            # Print partial on same line
            print(f"\rPartial: {transcript}          ", end='', flush=True)

    def on_committed_transcript(data):
        transcript = data.get('text', '')
        print(f"\n✅ Committed: {transcript}")

    def on_committed_transcript_with_timestamps(data):
        words = data.get('words', [])
        if words:
            print(f"   Timestamps: {words}")
        print("-" * 50)

    def on_error(error):
        print(f"\n❌ Error: {error}")
        stop_event.set()

    def on_close():
        print("\nConnection closed")
        stop_event.set()

    connection.on(RealtimeEvents.SESSION_STARTED, on_session_started)
    connection.on(RealtimeEvents.PARTIAL_TRANSCRIPT, on_partial_transcript)
    connection.on(RealtimeEvents.COMMITTED_TRANSCRIPT, on_committed_transcript)
    connection.on(RealtimeEvents.COMMITTED_TRANSCRIPT_WITH_TIMESTAMPS, on_committed_transcript_with_timestamps)
    connection.on(RealtimeEvents.ERROR, on_error)
    connection.on(RealtimeEvents.CLOSE, on_close)

    # Microphone callback - runs in separate thread
    def audio_callback(indata, frames, time, status):
        if status:
            print(f"\n⚠️ Audio status: {status}")
        # Convert float32 to int16 PCM
        audio_int16 = (indata[:, 0] * 32767).astype(np.int16)
        # Put in queue (thread-safe)
        audio_queue.put_nowait(audio_int16.tobytes())

    async def send_audio():
        """Send audio chunks from microphone to ElevenLabs"""
        try:
            while not stop_event.is_set():
                try:
                    # Get audio chunk from queue with timeout
                    chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
                    chunk_base64 = base64.b64encode(chunk).decode('utf-8')
                    await connection.send({"audio_base_64": chunk_base64, "sample_rate": SAMPLE_RATE})
                except asyncio.TimeoutError:
                    continue
        except Exception as e:
            print(f"\n❌ Error sending audio: {e}")
            stop_event.set()

    try:
        # Start microphone stream
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype=np.float32,
            blocksize=CHUNK_SIZE,
            callback=audio_callback
        )
        
        with stream:
            # Run the audio sender
            sender_task = asyncio.create_task(send_audio())
            
            # Wait until stopped
            await stop_event.wait()
            
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping...")
        # Commit final transcript before closing
        try:
            await connection.commit()
            await asyncio.sleep(1)  # Wait for final transcript
        except:
            pass
    finally:
        stop_event.set()
        await connection.close()

if __name__ == "__main__":
    asyncio.run(main())