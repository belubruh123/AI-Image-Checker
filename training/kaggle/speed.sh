#!/usr/bin/env bash
# What the machine offers, and how fast the real training steps are on it.
curl -sSI -m 20 https://huggingface.co | head -1
nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g | head -2; df -h / /tmp /kaggle/working | cat
python -V; python -c "import torch,timm,cv2,transformers;print(torch.__version__,timm.__version__,cv2.__version__,transformers.__version__,torch.cuda.device_count(),torch.cuda.is_bf16_supported(False))"
pip install -q "timm==1.0.32" --no-deps 2>&1 | tail -1
python kaggle/speed.py
