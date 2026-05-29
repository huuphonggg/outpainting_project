import os
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

def create_image_grid(img_list, rows, cols):
    w, h = img_list[0].size
    grid = Image.new('RGB', size=(cols*w, rows*h))
    for i, img in enumerate(img_list):
        grid.paste(img, box=(i%cols*w, i//cols*h))
    return grid

def evaluate_lora(base_model_path="runwayml/stable-diffusion-v1-5", lora_path="models/lora/chuamotcot.safetensors"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # Prompts đánh giá
    prompts = [
        "a photorealistic image of chuamotcot_architecture in the morning light",
        "A beautiful sunny day at chuamotcot_architecture, 8k resolution, highly detailed",
        "Cyberpunk style neon chuamotcot_architecture reflection in water",
        "A wide panorama view of chuamotcot_architecture surrounded by lotus trees"
    ]

    print("[1] Loading Base Model...")
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model_path,
        torch_dtype=dtype,
        safety_checker=None
    )
    if device == "cuda":
        pipe.enable_model_cpu_offload()

    # Tạo ảnh từ model gốc (Vẽ theo prompt, chả biết chuamotcot là ai)
    base_images = []
    print("Generating baseline images...")
    for p in prompts:
        generator = torch.Generator("cuda").manual_seed(42)
        img = pipe(p, num_inference_steps=20, generator=generator).images[0]
        base_images.append(img)

    # Nạp LoRA
    if os.path.exists(lora_path):
        print(f"[2] Loading LoRA weights from {lora_path}")
        pipe.load_lora_weights(os.path.dirname(lora_path), weight_name=os.path.basename(lora_path))
    else:
        print(f"Lỗi: Không tìm thấy file lora {lora_path}. Đang sinh thêm ảnh base cho cột bên phải tạm thời.")

    lora_images = []
    print("Generating loRA-enhanced images...")
    for p in prompts:
        generator = torch.Generator("cuda").manual_seed(42)
        # Giữ nguyên seed để ra cùng loại cấu trúc, chỉ khác biệt về thiết kế do LoRA
        img = pipe(p, num_inference_steps=20, generator=generator, cross_attention_kwargs={"scale": 0.8}).images[0]
        lora_images.append(img)

    print("[3] Stitching Comparison Grid...")
    # Tính chất: Cột Trái là Base - Cột Phải là LoRA
    # Tạo layout lưới (4x2) : 4 prompt, 2 phiên bản
    combined_images = []
    for i in range(len(prompts)):
        combined_images.append(base_images[i])
        combined_images.append(lora_images[i])

    # Tổng cộng 8 ảnh => Lưới 4 hàng, 2 cột
    final_grid = create_image_grid(combined_images, rows=len(prompts), cols=2)
    final_path = "evaluation_grid.jpg"
    final_grid.save(final_path)
    
    print(f"Evaluation complete! Vui lòng mở file {final_path} để xem kết quả đánh giá (Trái: Chưa học - Phải: Đã học LoRA).")

if __name__ == "__main__":
    evaluate_lora()
