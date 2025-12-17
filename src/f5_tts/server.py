import os
import json
import tempfile
import re
import logging
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
import soundfile as sf
from f5_tts.api import F5TTS
from cached_path import cached_path
from f5_tts.infer.infer_gradio import generate_multistyle_speech
import numpy as np

base_dir = os.path.dirname(__file__)
app = FastAPI(title="F5-TTS API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load additional speech types from JSON
ADDITIONAL_SPEECH_TYPES_PATH = os.path.join(base_dir, "additional_speech_types.json")
def load_additional_speech_types():
    if os.path.exists(ADDITIONAL_SPEECH_TYPES_PATH):
        with open(ADDITIONAL_SPEECH_TYPES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_additional_speech_types(speech_types):
    with open(ADDITIONAL_SPEECH_TYPES_PATH, "w", encoding="utf-8") as f:
        json.dump(speech_types, f, ensure_ascii=False, indent=2)

f5tts = None

def init_model():
    global f5tts
    if f5tts is None:
        f5tts = F5TTS(
            ckpt_file=str(cached_path("hf://jpgallegoar/F5-Spanish/model_1200000.safetensors"))
        )

@app.on_event("startup")
async def startup_event():
    init_model()

max_speech_types = 100
num_additional_speech_types = max_speech_types - 1

class SpeechType(BaseModel):
    name: str
    audio: str
    ref_text: str

class GenerateRequest(BaseModel):
    regular_audio: str
    regular_ref_text: str
    gen_text: str
    model_choice: Optional[str] = "F5-TTS"
    remove_silence: Optional[bool] = False
    additional_speech_types: Optional[List[SpeechType]] = None

    @validator('gen_text')
    def validate_gen_text(cls, v):
        if not v.strip():
            raise ValueError("Generated text cannot be empty")
        return v

class SimpleGenerateRequest(BaseModel):
    text: str

    @validator('text')
    def validate_text(cls, v):
        if not v.strip():
            raise ValueError("Text cannot be empty")
        return v

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info(f"Request: {request.method} {request.url}")
    try:
        response = await call_next(request)
        logger.info(f"Response status: {response.status_code}")
        return response
    except Exception as e:
        logger.error(f"Request failed: {str(e)}", exc_info=True)
        raise

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.error(f"HTTP Exception: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )

def parse_styled_text(text: str, speech_types: List[dict]) -> List[tuple]:
    """Parse text with style markers like {Style} Text. Defaults to {Regular} if no initial style."""
    logger.info(f"Parsing text: {text}")
    logger.info(f"Available speech types: {[st.get('name') for st in speech_types]}")
    
    # Check if text starts with a style marker
    if not re.match(r'^\{[^}]+\}', text):
        text = "{Regular} " + text
        logger.info(f"Added Regular style. New text: {text}")

    style_map = {st["name"]: st for st in speech_types}
    
    # Ensure Regular style exists
    if "Regular" not in style_map:
        logger.error("Regular style not found in speech types")
        raise HTTPException(
            status_code=400,
            detail="'Regular' style not found in speech types. Please add a Regular style."
        )
    
    pattern = r'\{([^}]+)\}([^{]+)'
    matches = re.finditer(pattern, text)
    segments = []
    
    for match in matches:
        style_name, content = match.groups()
        style = style_map.get(style_name)
        if not style:
            raise HTTPException(
                status_code=400,
                detail=f"Style '{style_name}' not found. Available styles: {list(style_map.keys())}"
            )
        segments.append((style, content.strip()))
    
    if not segments:
        raise HTTPException(
            status_code=400,
            detail="No valid styled text segments found. Format: {Style}Text"
        )
    
    return segments

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/speech_types")
def get_speech_types():
    return load_additional_speech_types()

@app.post("/speech_types")
def add_speech_type(speech_type: SpeechType):
    speech_types = load_additional_speech_types()
    speech_types.append(speech_type.dict())
    save_additional_speech_types(speech_types)
    return {"status": "ok", "speech_types": speech_types}

@app.post("/generate")
def generate_speech(req: SimpleGenerateRequest, background_tasks: BackgroundTasks):
    try:
        speech_types = load_additional_speech_types()
        segments = parse_styled_text(req.text, speech_types)  # HTTPExceptions will propagate up
        logger.info(f"Parsed segments: {segments}")
        
        num_additional_speech_types = max_speech_types - 1
        speech_type_names = [""] * num_additional_speech_types
        speech_type_audios = [""] * num_additional_speech_types
        speech_type_ref_texts = [""] * num_additional_speech_types

        for i, st in enumerate(speech_types):
            if i >= num_additional_speech_types:
                break
            speech_type_names[i] = st.get("name", "")
            speech_type_audios[i] = os.path.join(base_dir, st.get("audio", ""))
            speech_type_ref_texts[i] = st.get("ref_text")

        if segments:
            regular_style = segments[0][0]
            regular_audio = os.path.join(base_dir, regular_style.get("audio", ""))
            regular_ref_text = regular_style.get("ref_text")

            result = generate_multistyle_speech(
                regular_audio,
                regular_ref_text,
                req.text,
                *speech_type_names,
                *speech_type_audios,
                *speech_type_ref_texts,
                "F5-TTS",
                False
            )

            if not result:
                raise HTTPException(
                    status_code=500,
                    detail="Failed to generate speech"
                )

            sr, audio = result

            # Create a temporary file and clean it up after sending
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            temp_file_path = temp_file.name
            sf.write(temp_file_path, audio, sr)
            
            def cleanup_temp_file():
                try:
                    os.unlink(temp_file_path)
                except:
                    pass
            
            background_tasks.add_task(cleanup_temp_file)
            
            return FileResponse(
                temp_file_path,
                media_type="audio/wav",
                filename="generated_speech.wav"
            )

        else:
            raise HTTPException(
                status_code=400,
                detail="No text segments found"
            )

    except HTTPException as he:
        # Let FastAPI HTTPExceptions propagate up
        raise he
    except Exception as e:
        # Log unexpected errors and wrap them
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
