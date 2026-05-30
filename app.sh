#!/bin/bash

source ~/qwen3-tts/bin/activate  

export MODEL_MODE=design 

uvicorn api_server:app --host 0.0.0.0 --port 9090