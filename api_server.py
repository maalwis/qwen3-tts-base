import asyncio
import io
import sys
import os
import glob
import uuid
import pathlib
import tempfile
from enum import Enum
from typing import Optional, Dict

import numpy as np
import soundfile as sf
import torch

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

# ── local package path ────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

HF_HOME = os.environ.get("HF_HOME", os.path.join(os.path.dirname(__file__), "hf-model-cache"))
os.environ["HF_HOME"] = HF_HOME
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

# ── model path resolver ───────────────────────────────────────────────────────

def _resolve_model_path(repo_dir: str) -> str:
    """Pick the latest snapshot from a HF cache repo directory."""
    snapshots = sorted(glob.glob(os.path.join(repo_dir, "snapshots", "*")))
    if not snapshots:
        raise RuntimeError(
            f"No snapshots found under {repo_dir}. "
            f"Is hf-model-cache mounted correctly to HF_HOME={HF_HOME}?"
        )
    return snapshots[-1]


# Base model (voice clone)
CLONE_REPO_DIR = os.environ.get(
    "QWEN_TTS_REPO_DIR",
    os.path.join(HF_HOME, "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base"),
)
CLONE_MODEL_PATH = (
    os.path.join(CLONE_REPO_DIR, "snapshots", os.environ["QWEN_TTS_SNAPSHOT"])
    if os.environ.get("QWEN_TTS_SNAPSHOT")
    else _resolve_model_path(CLONE_REPO_DIR)
)

# CustomVoice model
CUSTOM_REPO_DIR = os.environ.get(
    "QWEN_TTS_CUSTOM_REPO_DIR",
    os.path.join(HF_HOME, "models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice"),
)
CUSTOM_MODEL_PATH = (
    os.path.join(CUSTOM_REPO_DIR, "snapshots", os.environ["QWEN_TTS_CUSTOM_SNAPSHOT"])
    if os.environ.get("QWEN_TTS_CUSTOM_SNAPSHOT")
    else _resolve_model_path(CUSTOM_REPO_DIR)
)

# VoiceDesign model
DESIGN_REPO_DIR = os.environ.get(
    "QWEN_TTS_DESIGN_REPO_DIR",
    os.path.join(HF_HOME, "models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign"),
)
DESIGN_MODEL_PATH = (
    os.path.join(DESIGN_REPO_DIR, "snapshots", os.environ["QWEN_TTS_DESIGN_SNAPSHOT"])
    if os.environ.get("QWEN_TTS_DESIGN_SNAPSHOT")
    else _resolve_model_path(DESIGN_REPO_DIR)
)

# ── app ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Qwen3-TTS API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

tts_clone:  Optional[Qwen3TTSModel] = None
tts_custom: Optional[Qwen3TTSModel] = None
tts_design: Optional[Qwen3TTSModel] = None

# Set MODEL_MODE before starting:
#   MODEL_MODE=clone   uvicorn api_server:app --port 9090
#   MODEL_MODE=custom  uvicorn api_server:app --port 9090
#   MODEL_MODE=design  uvicorn api_server:app --port 9090
MODEL_MODE  = os.environ.get("MODEL_MODE")
VALID_MODES = {"clone", "custom", "design"}

# ── queue job model ───────────────────────────────────────────────────────────

class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE    = "done"
    ERROR   = "error"


class TTSJob:
    def __init__(self, job_id: str, params: dict, audio_bytes: bytes, filename: str):
        self.job_id      = job_id
        self.params      = params        # dict of all generation parameters
        self.audio_bytes = audio_bytes   # raw bytes of the uploaded ref audio
        self.filename    = filename      # desired output name e.g. "narration_01.wav"
        self.status      = JobStatus.PENDING
        self.result: Optional[io.BytesIO] = None
        self.error:  Optional[str]        = None
        self.event       = asyncio.Event()  # set when job finishes (done or error)


# in-memory job store  {job_id: TTSJob}
job_store: Dict[str, TTSJob] = {}

# single-capacity asyncio queue — serialises GPU access
clone_queue: asyncio.Queue = asyncio.Queue()

# ── startup / model loading ───────────────────────────────────────────────────

def _load_models_sync():
    global tts_clone, tts_custom, tts_design

    if MODEL_MODE not in VALID_MODES:
        raise RuntimeError(
            f"MODEL_MODE='{MODEL_MODE}' is invalid. "
            f"Set MODEL_MODE to one of: {', '.join(sorted(VALID_MODES))}."
        )

    from transformers import AutoConfig, AutoModel, AutoProcessor
    from qwen_tts.core.models import (
        Qwen3TTSConfig,
        Qwen3TTSForConditionalGeneration,
        Qwen3TTSProcessor,
    )
    AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
    AutoModel.register(Qwen3TTSConfig, Qwen3TTSForConditionalGeneration)
    AutoProcessor.register(Qwen3TTSConfig, Qwen3TTSProcessor)

    if MODEL_MODE == "clone":
        print(f"[MODEL] Loading CLONE from: {CLONE_MODEL_PATH}", flush=True)
        tts_clone = Qwen3TTSModel.from_pretrained(CLONE_MODEL_PATH, attn_implementation="eager")
        tts_clone.model.eval()
        print("Clone model ready.", flush=True)

    elif MODEL_MODE == "custom":
        print("Loading Qwen3-TTS custom-voice model …", flush=True)
        tts_custom = Qwen3TTSModel.from_pretrained(CUSTOM_MODEL_PATH, attn_implementation="eager")
        tts_custom.model.eval()
        print("Custom-voice model ready.", flush=True)

    elif MODEL_MODE == "design":
        print("Loading Qwen3-TTS voice-design model …", flush=True)
        tts_design = Qwen3TTSModel.from_pretrained(DESIGN_MODEL_PATH, attn_implementation="eager")
        tts_design.model.eval()
        print("Voice-design model ready.", flush=True)


async def _clone_worker():
    """
    Single async worker that drains clone_queue one job at a time.
    Uses run_in_executor so the blocking model call doesn't stall the event loop.
    """
    loop = asyncio.get_event_loop()

    while True:
        job: TTSJob = await clone_queue.get()
        job.status = JobStatus.RUNNING

        try:
            # write ref audio to a temp file (model expects a path)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(job.audio_bytes)
                tmp_path = tmp.name

            p = job.params

            def _run():
                return tts_clone.generate_voice_clone(
                    text               = p["text"],
                    language           = p["language"],
                    ref_audio          = tmp_path,
                    ref_text           = p["ref_text"] if not p["x_vector_only"] else None,
                    x_vector_only_mode = p["x_vector_only"],
                    temperature        = p["temperature"],
                    top_p              = p["top_p"],
                    max_new_tokens     = p["max_new_tokens"],
                )

            wavs, fs = await loop.run_in_executor(None, _run)
            pathlib.Path(tmp_path).unlink(missing_ok=True)

            job.result = wav_to_bytes(wavs[0], fs)
            job.status = JobStatus.DONE

        except Exception as exc:
            job.error  = str(exc)
            job.status = JobStatus.ERROR

        finally:
            job.event.set()          # release any /wait/{job_id} waiters
            clone_queue.task_done()


@app.on_event("startup")
async def startup():
    # load models (blocking — runs before the server accepts traffic)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _load_models_sync)

    # start the single clone worker
    if MODEL_MODE == "clone":
        asyncio.create_task(_clone_worker())

# ── helpers ───────────────────────────────────────────────────────────────────

def wav_to_bytes(audio: np.ndarray, sample_rate: int) -> io.BytesIO:
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf


def _normalise_filename(name: str) -> str:
    name = name.strip() or "output"
    if not name.lower().endswith(".wav"):
        name += ".wav"
    return name

# ── health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status"             : "ok",
        "clone_model_loaded" : tts_clone  is not None,
        "custom_model_loaded": tts_custom is not None,
        "design_model_loaded": tts_design is not None,
    }

# ═══════════════════════════════════════════════════════════════════════════════
# CLONE — direct (single request, blocking response)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/tts/clone")
async def tts_clone_endpoint(
    text           : str   = Form(...),
    ref_text       : str   = Form(""),
    language       : str   = Form("Auto"),
    x_vector_only  : bool  = Form(False),
    temperature    : float = Form(0.9),
    top_p          : float = Form(1.0),
    max_new_tokens : int   = Form(2048),
    ref_audio      : UploadFile = File(...),
):
    """
    Voice-clone — synchronous, returns WAV immediately.

    Form fields
    -----------
    text           : text to synthesise
    ref_text       : transcript of ref_audio (required when x_vector_only=false)
    language       : "Auto" | "English" | "Chinese" | …
    x_vector_only  : clone tone/timbre without a transcript
    temperature    : sampling temperature  (default 0.9)
    top_p          : nucleus sampling      (default 1.0)
    max_new_tokens : max codec tokens      (default 2048)
    ref_audio      : WAV/MP3 reference file (multipart)
    """
    if tts_clone is None:
        raise HTTPException(503, "Clone model not loaded. Restart with MODEL_MODE=clone.")
    if not text.strip():
        raise HTTPException(400, "text cannot be empty")
    if not x_vector_only and not ref_text.strip():
        raise HTTPException(400, "ref_text is required when x_vector_only=false")

    audio_bytes = await ref_audio.read()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        loop = asyncio.get_event_loop()

        def _run():
            return tts_clone.generate_voice_clone(
                text               = text,
                language           = language,
                ref_audio          = tmp_path,
                ref_text           = ref_text if not x_vector_only else None,
                x_vector_only_mode = x_vector_only,
                temperature        = temperature,
                top_p              = top_p,
                max_new_tokens     = max_new_tokens,
            )

        wavs, fs = await loop.run_in_executor(None, _run)
    finally:
        pathlib.Path(tmp_path).unlink(missing_ok=True)

    buf = wav_to_bytes(wavs[0], fs)
    return StreamingResponse(
        buf,
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="output.wav"'},
    )

# ═══════════════════════════════════════════════════════════════════════════════
# CLONE QUEUE — enqueue / status / wait / list
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/tts/clone/enqueue")
async def enqueue_clone(
    text           : str   = Form(...),
    filename       : str   = Form("output"),
    ref_text       : str   = Form(""),
    language       : str   = Form("Auto"),
    x_vector_only  : bool  = Form(False),
    temperature    : float = Form(0.9),
    top_p          : float = Form(1.0),
    max_new_tokens : int   = Form(2048),
    ref_audio      : UploadFile = File(...),
):
    """
    Submit a clone job to the async queue.

    Returns immediately with a job_id.
    Poll  GET /tts/clone/status/{job_id}  to check progress, OR
    block GET /tts/clone/wait/{job_id}    to receive the WAV when ready.

    Additional form field vs /tts/clone
    ------------------------------------
    filename : desired output filename (e.g. "narration_01")
               .wav is appended automatically if missing.
    """
    if tts_clone is None:
        raise HTTPException(503, "Clone model not loaded. Restart with MODEL_MODE=clone.")
    if not text.strip():
        raise HTTPException(400, "text cannot be empty")
    if not x_vector_only and not ref_text.strip():
        raise HTTPException(400, "ref_text required when x_vector_only=false")

    fname       = _normalise_filename(filename)
    audio_bytes = await ref_audio.read()
    job_id      = str(uuid.uuid4())

    job = TTSJob(
        job_id      = job_id,
        params      = dict(
            text=text, ref_text=ref_text, language=language,
            x_vector_only=x_vector_only, temperature=temperature,
            top_p=top_p, max_new_tokens=max_new_tokens,
        ),
        audio_bytes = audio_bytes,
        filename    = fname,
    )
    job_store[job_id] = job
    await clone_queue.put(job)

    return JSONResponse({
        "job_id"        : job_id,
        "filename"      : fname,
        "status"        : job.status,
        "queue_position": clone_queue.qsize(),
    })


@app.get("/tts/clone/status/{job_id}")
def clone_status(job_id: str):
    """Non-blocking status check for a queued job."""
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(404, f"Job '{job_id}' not found")
    return {
        "job_id"  : job_id,
        "filename": job.filename,
        "status"  : job.status,
        "error"   : job.error,
    }


@app.get("/tts/clone/wait/{job_id}")
async def clone_wait(job_id: str):
    """
    Block until the job finishes, then stream the WAV file.

    Ideal for browser auto-download:
      const a = document.createElement('a');
      a.href = `${API}/tts/clone/wait/${job_id}`;
      a.download = filename;
      a.click();
    """
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(404, f"Job '{job_id}' not found")

    await job.event.wait()   # released by _clone_worker when done/error

    if job.status == JobStatus.ERROR:
        raise HTTPException(500, job.error or "Generation failed")

    job.result.seek(0)
    return StreamingResponse(
        job.result,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{job.filename}"'},
    )


@app.get("/tts/clone/queue")
def list_clone_queue():
    """Return all jobs in the store (pending, running, done, error)."""
    return [
        {
            "job_id"  : j.job_id,
            "filename": j.filename,
            "status"  : j.status,
            "error"   : j.error,
        }
        for j in job_store.values()
    ]


@app.delete("/tts/clone/queue")
def clear_done_jobs():
    """Remove all completed or errored jobs from the store."""
    to_delete = [jid for jid, j in job_store.items()
                 if j.status in (JobStatus.DONE, JobStatus.ERROR)]
    for jid in to_delete:
        del job_store[jid]
    return {"deleted": len(to_delete)}

# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM VOICE
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/tts/custom")
async def tts_custom_endpoint(
    text           : str   = Form(...),
    speaker        : str   = Form(...),
    language       : str   = Form("Auto"),
    instruct       : str   = Form(""),
    temperature    : float = Form(0.9),
    top_p          : float = Form(1.0),
    max_new_tokens : int   = Form(2048),
):
    """
    Custom-voice endpoint — uses a predefined speaker from the CustomVoice model.

    Form fields
    -----------
    text          : text to synthesise
    speaker       : speaker name (see GET /info/custom for available speakers)
    language      : "Auto" | "English" | …
    instruct      : optional style instruction (ignored by 0.6B model)
    temperature   : sampling temperature
    top_p         : nucleus sampling
    max_new_tokens: max codec tokens
    """
    if tts_custom is None:
        raise HTTPException(503, "Custom model not loaded. Restart with MODEL_MODE=custom.")
    if not text.strip():
        raise HTTPException(400, "text cannot be empty")
    if not speaker.strip():
        raise HTTPException(400, "speaker cannot be empty")

    loop = asyncio.get_event_loop()

    def _run():
        return tts_custom.generate_custom_voice(
            text           = text,
            speaker        = speaker,
            language       = language,
            instruct       = instruct or None,
            temperature    = temperature,
            top_p          = top_p,
            max_new_tokens = max_new_tokens,
        )

    try:
        wavs, fs = await loop.run_in_executor(None, _run)
    except ValueError as e:
        raise HTTPException(400, str(e))

    buf = wav_to_bytes(wavs[0], fs)
    return StreamingResponse(
        buf,
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="output.wav"'},
    )

# ═══════════════════════════════════════════════════════════════════════════════
# VOICE DESIGN
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/tts/design")
async def tts_design_endpoint(
    text           : str   = Form(...),
    instruct       : str   = Form(...),
    language       : str   = Form("Auto"),
    temperature    : float = Form(0.9),
    top_p          : float = Form(1.0),
    max_new_tokens : int   = Form(2048),
):
    """
    Voice-design endpoint — describe the desired voice in natural language.

    Form fields
    -----------
    text          : text to synthesise
    instruct      : natural-language voice description
                    e.g. "A calm, deep male voice with a slight British accent"
    language      : "Auto" | "English" | …
    temperature   : sampling temperature
    top_p         : nucleus sampling
    max_new_tokens: max codec tokens
    """
    if tts_design is None:
        raise HTTPException(503, "Voice-design model not loaded. Restart with MODEL_MODE=design.")
    if not text.strip():
        raise HTTPException(400, "text cannot be empty")
    if not instruct.strip():
        raise HTTPException(400, "instruct cannot be empty — describe the voice you want")

    loop = asyncio.get_event_loop()

    def _run():
        return tts_design.generate_voice_design(
            text           = text,
            instruct       = instruct,
            language       = language,
            temperature    = temperature,
            top_p          = top_p,
            max_new_tokens = max_new_tokens,
        )

    try:
        wavs, fs = await loop.run_in_executor(None, _run)
    except ValueError as e:
        raise HTTPException(400, str(e))

    buf = wav_to_bytes(wavs[0], fs)
    return StreamingResponse(
        buf,
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="output.wav"'},
    )

# ═══════════════════════════════════════════════════════════════════════════════
# INFO
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/info")
def info():
    """Info for the clone model."""
    if tts_clone is None:
        raise HTTPException(503, "Clone model not loaded yet")
    return {
        "model_type"        : getattr(tts_clone.model, "tts_model_type", "unknown"),
        "supported_languages": tts_clone.get_supported_languages(),
        "supported_speakers" : tts_clone.get_supported_speakers(),
    }


@app.get("/info/custom")
def info_custom():
    """Info for the custom-voice model, including available speakers."""
    if tts_custom is None:
        raise HTTPException(503, "Custom-voice model not loaded yet")
    return {
        "model_type"        : getattr(tts_custom.model, "tts_model_type", "unknown"),
        "supported_languages": tts_custom.get_supported_languages(),
        "supported_speakers" : tts_custom.get_supported_speakers(),
    }


@app.get("/info/design")
def info_design():
    """Info for the voice-design model."""
    if tts_design is None:
        raise HTTPException(503, "Voice-design model not loaded yet")
    return {
        "model_type"        : getattr(tts_design.model, "tts_model_type", "unknown"),
        "supported_languages": tts_design.get_supported_languages(),
        "supported_speakers" : tts_design.get_supported_speakers(),
    }
