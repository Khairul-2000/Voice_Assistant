import asyncio
import websockets
import json
import pyaudio
import os
from dotenv import load_dotenv

load_dotenv()

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")



async def speech_to_text():
    uri = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
    
    # Define the headers with your API key
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY
    }

    # Connect to the WebSocket server
    async with websockets.connect(uri, additional_headers=headers) as websocket:
        print("Connected to the WebSocket server")

        # Initialize PyAudio to capture audio from the microphone
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16,
                        channels=1,
                        rate=16000,
                        input=True,
                        frames_per_buffer=1024)
        
        try:
            # Continuously stream audio to the server
            while True:
                # Capture audio chunk
                data = stream.read(1024)

                # Send the audio chunk to the WebSocket server
                await websocket.send(data)

                # Wait for the transcription response from the server
                response = await websocket.recv()
                print(f"Transcription: {response}")

        except Exception as e:
            print(f"Error: {e}")
        finally:
            # Clean up and close the stream
            stream.stop_stream()
            stream.close()
            print("Connection closed")

# Run the asyncio event loop
asyncio.run(speech_to_text())
