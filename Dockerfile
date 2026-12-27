FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_XET_HIGH_PERFORMANCE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONPATH="/app:/app/FORA:/app/dinov3" \
    FORA_WEIGHTS_DIR="/app/fora_weights"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl unzip libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Clone FORA, pinned DINOv3 (6876159), and CADS
RUN git clone --depth 1 https://github.com/forithmus/FORA.git /app/FORA && \
    git clone --depth 1 https://github.com/facebookresearch/dinov3.git /app/dinov3 && \
    git -C /app/dinov3 checkout 6876159 && \
    git clone --depth 1 https://github.com/murong-xu/CADS.git /app/CADS

RUN pip install --no-cache-dir \
    runpod requests pydicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg python-gdcm \
    nibabel h5py scipy pillow huggingface_hub hf_transfer hf_xet transformers pandas && \
    pip install --no-cache-dir --no-deps -e /app/FORA && \
    pip install --no-cache-dir -e /app/CADS

# Pre-cache public CADS weights (tasks 551-559) in the image so cold starts avoid re-downloading CADS ($0/mo idle)
RUN python -c "from cads.utils.libs import setup_nnunet_env, check_or_download_model_weights; setup_nnunet_env('research'); [check_or_download_model_weights(t, 'research') for t in range(551, 560)]"

COPY ct_prepare_pacs.py run_ct_benchmark.py fora_clinical_postprocess.py caliper_geom_export.py evidence_map_export.py handler.py /app/

RUN python -m compileall -q /app/FORA /app/CADS /app/ct_prepare_pacs.py /app/run_ct_benchmark.py /app/fora_clinical_postprocess.py /app/caliper_geom_export.py /app/evidence_map_export.py /app/handler.py && \
    python /app/caliper_geom_export.py --self-test && \
    python /app/evidence_map_export.py --self-test

CMD ["python", "-u", "/app/handler.py"]
