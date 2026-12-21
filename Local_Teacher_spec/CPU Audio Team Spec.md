cd C:\EchoSight
python -m venv .venv_audio
.\.venv_audio\Scripts\Activate.ps1

pip install --upgrade pip
pip install torch torchaudio soundfile numpy
pip install optimum[onnxruntime] transformers   # CED (mispeech/ced-base ONNX)
pip install "open_clip_torch>=4.2.1"           # CLAP2 (laion/clap2-medium-audioxl-s1B)
pip install qwen-asr                           # Qwen3-ASR 1.7B + Qwen3-ForcedAligner-0.6B