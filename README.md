# Voice Assistant API

A voice-to-voice assistant using ElevenLabs for speech-to-text (STT) and text-to-speech (TTS), with OpenAI GPT for AI responses.

## Features

- **Speech-to-Text**: Uses OpenAI Whisper for accurate transcription
- **AI Responses**: Powered by OpenAI GPT-4o-mini
- **Text-to-Speech**: Natural voice synthesis with ElevenLabs
- **Conversation Memory**: Maintains context across messages
- **Beautiful UI**: Responsive phone-like interface with animated orb

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
```

Edit `.env` and add your keys:
- `ELEVENLABS_API_KEY`: Get from [ElevenLabs](https://elevenlabs.io/)
- `OPENAI_API_KEY`: Get from [OpenAI Platform](https://platform.openai.com/)

### 3. Run the Server

```bash
python main.py
```

Or with uvicorn directly:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

### 4. Open the Frontend

Open `index.html` in a web browser, or serve it:

```bash
# Using Python's built-in server
python -m http.server 3000

# Then open http://localhost:3000/index.html
```

## API Endpoints

### `GET /`
Health check endpoint.

### `POST /api/voice-to-voice`
Main endpoint for voice interaction.

**Request (multipart/form-data):**
- `audio`: Audio file (webm, mp3, wav, etc.)
- `voice_id` (optional): ElevenLabs voice ID

**Response:**
```json
{
  "success": true,
  "user_text": "Transcribed user speech",
  "ai_text": "AI response text",
  "audio_url": "/audio/uuid.mp3"
}
```

### `POST /api/speech-to-text`
Convert audio to text only.

**Request (multipart/form-data):**
- `audio`: Audio file

**Response:**
```json
{
  "success": true,
  "text": "Transcribed text"
}
```

### `POST /api/text-to-speech`
Convert text to audio.

**Request (form-data):**
- `text`: Text to convert
- `voice_id` (optional): ElevenLabs voice ID

**Response:**
```json
{
  "success": true,
  "audio_url": "/audio/uuid.mp3"
}
```

### `POST /api/chat`
Text-based chat with optional audio response.

**Request (form-data):**
- `message`: User message
- `voice_id` (optional): ElevenLabs voice ID
- `include_audio` (optional): Whether to include TTS audio (default: true)

### `POST /api/reset`
Reset the conversation history.

### `GET /api/voices`
Get list of available voices.

### `POST /api/cleanup`
Clean up old audio files.

**Query params:**
- `max_age_hours` (optional): Delete files older than this (default: 24)

## Available Voices

| Voice ID | Name |
|----------|------|
| pNInz6obpgDQGcFmaJgB | Adam |
| 21m00Tcm4TlvDq8ikWAM | Rachel |
| AZnzlk1XvdvUeBnXmlld | Domi |
| EXAVITQu4vr4xnSDxMaL | Bella |
| ErXwobaYiN019PkySvjV | Antoni |
| MF3mGyEYCl7XYWbV9V6O | Elli |
| TxGEqnHWrfWFTfGW9XjX | Josh |
| VR6AewLTigWG4xSOukaG | Arnold |

## Project Structure

```
voice_assistant/
├── main.py           # FastAPI application
├── index.html        # Frontend UI
├── requirements.txt  # Python dependencies
├── .env.example      # Environment variables template
├── .env              # Your environment variables (create this)
├── uploads/          # Temporary upload storage (auto-created)
└── audio_output/     # Generated audio files (auto-created)
```

## Frontend Usage

1. Click the microphone button or tap the orb to start recording
2. Speak your message
3. Click again to stop recording
4. Wait for processing (STT → AI → TTS)
5. Listen to the response
6. Click the X button to reset the conversation

## Configuration

In the frontend, click the settings icon to:
- Change the server URL
- Select a different voice

Settings are saved to localStorage.

## Troubleshooting

**"Could not access microphone"**
- Make sure you're using HTTPS or localhost
- Check browser permissions

**"Server not available"**
- Verify the server is running
- Check the server URL in settings
- Ensure CORS is properly configured

**"Could not transcribe audio"**
- Speak clearly and loud enough
- Check your ElevenLabs API key
- Ensure the audio format is supported

## License

MIT