""" transcriber """

import os
import asyncio
import threading
from typing import Optional

import torch
import numpy as np

import whisper
from whisper import Whisper

from whisperflow import config


models = {}
_models_lock = threading.Lock()


def resolve_model_path(file_name: str) -> Optional[str]:
    """validate a model name and return its path inside the models dir if present"""
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    path = os.path.normpath(os.path.join(models_dir, file_name))
    if os.path.isfile(path):
        return path
    return None


def get_model(file_name: Optional[str] = None) -> Whisper:
    """load a model from disk or auto-download from OpenAI, caching one shared instance (thread-safe)"""
    name = file_name or config.DEFAULT_MODEL
    if name not in models:
        path = resolve_model_path(name)
        model_target = path if path else name.replace(".pt", "")
        with _models_lock:
            if name not in models:
                models[name] = whisper.load_model(model_target).to(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
    return models[name]


def list_available_models() -> list:
    """list all .pt models available in the models directory"""
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    if not os.path.isdir(models_dir):
        return []
    return [f for f in os.listdir(models_dir) if f.endswith(".pt")]


def transcribe_pcm_chunks(
    model: Whisper,
    chunks: list,
    lang: Optional[str] = None,
    temperature: Optional[float] = None,
    log_prob: Optional[float] = None,
    initial_prompt: Optional[str] = None,
) -> dict:
    """transcribes pcm chunks list with customizable decoding parameters"""
    arr = (
        np.frombuffer(b"".join(chunks), np.int16).flatten().astype(np.float32) / 32768.0
    )
    language = lang if lang is not None else config.DEFAULT_LANGUAGE
    temp = temperature if temperature is not None else config.DEFAULT_TEMPERATURE
    lp = log_prob if log_prob is not None else config.DEFAULT_LOGPROB_THRESHOLD
    prompt = initial_prompt if initial_prompt is not None else config.DEFAULT_INITIAL_PROMPT

    kwargs = {
        "fp16": torch.cuda.is_available(),
        "logprob_threshold": lp,
        "temperature": temp,
    }
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["initial_prompt"] = prompt

    return model.transcribe(arr, **kwargs)


async def transcribe_pcm_chunks_async(
    model: Whisper,
    chunks: list,
    lang: Optional[str] = None,
    temperature: Optional[float] = None,
    log_prob: Optional[float] = None,
    initial_prompt: Optional[str] = None,
) -> dict:
    """transcribes pcm chunks async with customizable decoding parameters"""
    return await asyncio.get_running_loop().run_in_executor(
        None, transcribe_pcm_chunks, model, chunks, lang, temperature, log_prob, initial_prompt
    )
