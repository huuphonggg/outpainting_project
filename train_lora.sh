#!/bin/bash
# ==============================================================================
# LORA TRAINING SCRIPT (OPTIMIZED FOR 4GB VRAM & LARGE DATASET)
# ==============================================================================

# Điều kiện tiên quyết: Bạn cần phải clone kho chứa Kohya-ss (sd-scripts)
# git clone https://github.com/kohya-ss/sd-scripts.git
# cd sd-scripts
# python -m venv venv
# source venv/bin/activate
# pip install -r requirements.txt

# --- THƯ MỤC CHỨA CHƯƠNG TRÌNH KOHYA ---
KOHYA_DIR="./sd-scripts"

# --- ĐƯỜNG DẪN DỮ LIỆU ---
# Dataset đã được tạo cấu trúc chuẩn bởi file prepare_dataset.py ở thư mục: dataset/train_data/1_vietnam_landscape
TRAIN_DATA_DIR="$(pwd)/dataset/train_data"
OUTPUT_DIR="$(pwd)/models/lora"
mkdir -p "${OUTPUT_DIR}"

DEFAULT_MODEL="runwayml/stable-diffusion-v1-5" 

echo "Starting LoRA training with 4GB VRAM Optimization..."

export ACCELERATE_CONFIG="./accelerate_config.yaml"

cd "${KOHYA_DIR}" || { exit 1; }

# Kích hoạt đúng môi trường chứa thư viện của hãng Kohya
source venv/bin/activate

accelerate launch --num_cpu_threads_per_process=2 "train_network.py" \
  --pretrained_model_name_or_path="${DEFAULT_MODEL}" \
  --train_data_dir="${TRAIN_DATA_DIR}" \
  --output_dir="${OUTPUT_DIR}" \
  --output_name="vietnam_landscape" \
  --resolution="512,512" \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_epochs=10 \
  --learning_rate=1e-4 \
  --network_dim=128 \
  --network_alpha=64 \
  --optimizer_type="AdamW8bit" \
  --mixed_precision="fp16" \
  --save_precision="fp16" \
  --gradient_checkpointing \
  --sdpa \
  --cache_latents \
  --network_module="networks.lora"

echo "Training finished. Saved to ${OUTPUT_DIR}/vietnam_landscape.safetensors"
