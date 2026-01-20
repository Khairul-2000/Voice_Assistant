"""
Voice Assistant API - FastAPI backend using OpenAI Whisper/GPT and ElevenLabs TTS
"""

import os
import uuid
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from elevenlabs import VoiceSettings
from elevenlabs.client import ElevenLabs
from openai import OpenAI

# Load environment variables
load_dotenv()

# Configuration
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not ELEVENLABS_API_KEY:
    raise ValueError("ELEVENLABS_API_KEY environment variable is required")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

# Initialize clients
elevenlabs = ElevenLabs(api_key=ELEVENLABS_API_KEY)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Create directories with absolute paths (relative to this script)
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
AUDIO_OUTPUT_DIR = BASE_DIR / "audio_output"

# Ensure directories exist
UPLOAD_DIR.mkdir(exist_ok=True)
AUDIO_OUTPUT_DIR.mkdir(exist_ok=True)

print(f"Upload directory: {UPLOAD_DIR}")
print(f"Audio output directory: {AUDIO_OUTPUT_DIR}")

# FastAPI app
app = FastAPI(
    title="Voice Assistant API",
    description="Voice-to-voice assistant using OpenAI and ElevenLabs",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve audio files
app.mount("/audio", StaticFiles(directory=str(AUDIO_OUTPUT_DIR)), name="audio")

# Conversation history (in-memory)
conversation_history = []


def speech_to_text(audio_path: str) -> str:
    """Convert speech to text using OpenAI Whisper"""
    print(f"Transcribing audio from: {audio_path}")
    with open(audio_path, "rb") as audio_file:
        transcription = openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="text"
        )
    print(f"Transcription result: {transcription}")
    return transcription


def get_ai_response(user_text: str) -> str:
    """Get AI response from OpenAI"""
    global conversation_history
    
    # Add user message to history
    conversation_history.append({
        "role": "user",
        "content": user_text
    })
    
    # Keep only last 10 messages to avoid token limits
    if len(conversation_history) > 10:
        conversation_history = conversation_history[-10:]
    
    # System prompt for voice assistant
    system_prompt = """You are a helpful voice assistant. Keep your responses concise and conversational, 
as they will be converted to speech. Aim for responses that are 1-3 sentences unless more detail is needed.
Be friendly and natural in your tone."""
    
    # Call OpenAI API
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=500,
        messages=[
            {"role": "system", "content": system_prompt},
            *conversation_history
        ]
    )
    
    # Extract response text
    ai_text = response.choices[0].message.content
    
    # Add assistant response to history
    conversation_history.append({
        "role": "assistant",
        "content": ai_text
    })
    
    print(f"AI response: {ai_text}")
    return ai_text


def text_to_speech(text: str, voice_id: str = "pNInz6obpgDQGcFmaJgB") -> str:
    """Convert text to speech using ElevenLabs"""
    print(f"Converting to speech: {text[:50]}...")
    response = elevenlabs.text_to_speech.convert(
        voice_id=voice_id,
        output_format="mp3_22050_32",
        text=text,
        model_id="eleven_turbo_v2_5",
        voice_settings=VoiceSettings(
            stability=0.5,
            similarity_boost=0.75,
            style=0.0,
            use_speaker_boost=True,
            speed=1.0,
        ),
    )
    
    # Generate unique filename
    filename = f"{uuid.uuid4()}.mp3"
    filepath = AUDIO_OUTPUT_DIR / filename
    
    # Write audio to file
    with open(filepath, "wb") as f:
        for chunk in response:
            if chunk:
                f.write(chunk)
    
    print(f"Audio saved to: {filepath}")
    return filename


@app.get("/")
async def root():
    """Serve the main HTML page"""
    index_path = BASE_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path, media_type="text/html")
    return {
        "status": "ok",
        "message": "Voice Assistant API is running",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "message": "Voice Assistant API is running",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/voice-to-voice")
async def voice_to_voice(
    audio: UploadFile = File(...),
    voice_id: str = Form(default="pNInz6obpgDQGcFmaJgB")
):
    """
    Main voice-to-voice endpoint
    1. Receives audio file
    2. Converts speech to text (STT)
    3. Gets AI response
    4. Converts response to speech (TTS)
    5. Returns transcriptions and audio URL
    """
    temp_audio_path = None
    
    try:
        # Ensure upload directory exists
        UPLOAD_DIR.mkdir(exist_ok=True)
        
        # Generate unique filename
        filename = f"{uuid.uuid4()}_{audio.filename}"
        temp_audio_path = UPLOAD_DIR / filename
        
        print(f"Receiving audio file: {audio.filename}")
        print(f"Content type: {audio.content_type}")
        print(f"Saving to: {temp_audio_path}")
        
        # Read and save the uploaded file
        content = await audio.read()
        print(f"Received {len(content)} bytes")
        
        if len(content) == 0:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Empty audio file received",
                    "user_text": "",
                    "ai_text": "",
                    "audio_url": None
                }
            )
        
        # Write to file
        with open(temp_audio_path, "wb") as f:
            f.write(content)
        
        print(f"File saved successfully: {temp_audio_path.exists()}")
        
        # Step 1: Speech to Text
        user_text = speech_to_text(str(temp_audio_path))
        
        if not user_text or user_text.strip() == "":
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Could not transcribe audio",
                    "user_text": "",
                    "ai_text": "",
                    "audio_url": None
                }
            )
        
        # Step 2: Get AI Response
        ai_text = get_ai_response(user_text.strip())
        
        # Step 3: Text to Speech
        audio_filename = text_to_speech(ai_text, voice_id)
        audio_url = f"/audio/{audio_filename}"
        
        return {
            "success": True,
            "user_text": user_text.strip(),
            "ai_text": ai_text,
            "audio_url": audio_url
        }
    
    except Exception as e:
        import traceback
        print(f"Error in voice-to-voice: {str(e)}")
        print(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "user_text": "",
                "ai_text": "",
                "audio_url": None
            }
        )
    
    finally:
        # Cleanup temp file
        if temp_audio_path and temp_audio_path.exists():
            try:
                os.remove(temp_audio_path)
                print(f"Cleaned up temp file: {temp_audio_path}")
            except Exception as e:
                print(f"Failed to cleanup temp file: {e}")


@app.post("/api/text-to-speech")
async def api_text_to_speech(
    text: str = Form(...),
    voice_id: str = Form(default="pNInz6obpgDQGcFmaJgB")
):
    """Convert text to speech (TTS only)"""
    try:
        audio_filename = text_to_speech(text, voice_id)
        return {
            "success": True,
            "audio_url": f"/audio/{audio_filename}"
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.post("/api/speech-to-text")
async def api_speech_to_text(audio: UploadFile = File(...)):
    """Convert speech to text (STT only)"""
    temp_audio_path = None
    
    try:
        # Ensure upload directory exists
        UPLOAD_DIR.mkdir(exist_ok=True)
        
        # Save uploaded audio
        filename = f"{uuid.uuid4()}_{audio.filename}"
        temp_audio_path = UPLOAD_DIR / filename
        
        content = await audio.read()
        with open(temp_audio_path, "wb") as f:
            f.write(content)
        
        # Convert to text
        text = speech_to_text(str(temp_audio_path))
        
        return {
            "success": True,
            "text": text.strip() if text else ""
        }
    
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
    
    finally:
        if temp_audio_path and temp_audio_path.exists():
            try:
                os.remove(temp_audio_path)
            except Exception:
                pass


@app.post("/api/chat")
async def chat(
    message: str = Form(...),
    voice_id: str = Form(default="pNInz6obpgDQGcFmaJgB"),
    include_audio: bool = Form(default=True)
):
    """Text chat with optional audio response"""
    try:
        # Get AI response
        ai_text = get_ai_response(message)
        
        result = {
            "success": True,
            "user_text": message,
            "ai_text": ai_text,
            "audio_url": None
        }
        
        # Generate audio if requested
        if include_audio:
            audio_filename = text_to_speech(ai_text, voice_id)
            result["audio_url"] = f"/audio/{audio_filename}"
        
        return result
    
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.post("/api/reset")
async def reset_conversation():
    """Reset conversation history"""
    global conversation_history
    conversation_history = []
    return {"success": True, "message": "Conversation reset"}


@app.get("/api/voices")
async def get_voices():
    """Get available ElevenLabs voices"""
    voices = [
        {"id": "pNInz6obpgDQGcFmaJgB", "name": "Adam"},
        {"id": "21m00Tcm4TlvDq8ikWAM", "name": "Rachel"},
        {"id": "AZnzlk1XvdvUeBnXmlld", "name": "Domi"},
        {"id": "EXAVITQu4vr4xnSDxMaL", "name": "Bella"},
        {"id": "ErXwobaYiN019PkySvjV", "name": "Antoni"},
        {"id": "MF3mGyEYCl7XYWbV9V6O", "name": "Elli"},
        {"id": "TxGEqnHWrfWFTfGW9XjX", "name": "Josh"},
        {"id": "VR6AewLTigWG4xSOukaG", "name": "Arnold"},
    ]
    return {"voices": voices}


@app.post("/api/cleanup")
async def cleanup_old_files(max_age_hours: int = 24):
    """Remove audio files older than specified hours"""
    import time
    
    count = 0
    current_time = time.time()
    max_age_seconds = max_age_hours * 3600
    
    for filepath in AUDIO_OUTPUT_DIR.glob("*.mp3"):
        file_age = current_time - filepath.stat().st_mtime
        if file_age > max_age_seconds:
            filepath.unlink()
            count += 1
    
    return {"success": True, "deleted_files": count}


if __name__ == "__main__":
    import uvicorn
    print(f"Starting server...")
    print(f"Upload directory: {UPLOAD_DIR}")
    print(f"Audio output directory: {AUDIO_OUTPUT_DIR}")
    uvicorn.run(app, host="0.0.0.0", port=8000)