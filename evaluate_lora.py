import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm
import pandas as pd
from diffusers import AutoPipelineForInpainting
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from transformers import CLIPProcessor, CLIPModel
import random
import glob

def load_pipeline(lora_path=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("Loading SD Inpainting Pipeline...")
    pipe = AutoPipelineForInpainting.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=dtype,
        variant="fp16" if torch.cuda.is_available() else None
    )
    
    try:
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
    except Exception:
        pipe = pipe.to(device)

    if lora_path and os.path.exists(lora_path):
        pipe.load_lora_weights(os.path.dirname(lora_path), weight_name=os.path.basename(lora_path))
        print(f"Loaded LoRA: {lora_path}")
    else:
        print("No LoRA loaded. Running base model.")
        
    return pipe, device

def get_metrics(device):
    print("Loading Metrics (SSIM, PSNR, LPIPS, CLIP)...")
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type='vgg').to(device)
    
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    return ssim, psnr, lpips, clip_model, clip_processor

def calc_clip_score(image, text, model, processor, device):
    inputs = processor(text=[text], images=image, return_tensors="pt", padding=True).to(device)
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image
    return logits_per_image.item()

def create_outpainting_input(gt_image, padding=128):
    """
    Tạo canvas và mask từ ảnh Ground Truth 512x512.
    Ảnh GT sẽ bị cắt mất viền 128px mỗi cạnh, chỉ giữ lại lõi 256x256 ở giữa.
    """
    w, h = gt_image.size
    
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    inner_crop = gt_image.crop((padding, padding, w - padding, h - padding))
    canvas.paste(inner_crop, (padding, padding))
    
    mask = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([padding, padding, w - padding, h - padding], fill=0)
    
    mask = mask.filter(ImageFilter.GaussianBlur(radius=8))
    
    return canvas, mask

def pil_to_tensor(image, device):
    arr = np.array(image).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    tensor = torch.from_numpy(arr).unsqueeze(0).to(device)
    return tensor

def evaluate(lora_path, dataset_path, num_samples=10, output_csv="evaluation_results.csv"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ssim, psnr, lpips, clip_model, clip_processor = get_metrics(device)
    
    pipe, _ = load_pipeline(lora_path)
    
    # Tìm tất cả ảnh trong thư mục
    all_images = glob.glob(os.path.join(dataset_path, "*.jpg")) + glob.glob(os.path.join(dataset_path, "*.png"))
    if len(all_images) == 0:
        print(f"No images found in {dataset_path}")
        return
        
    random.seed(42)
    random.shuffle(all_images)
    test_images = all_images[:num_samples]
    
    results = []
    
    default_prompt = "A stunning scene, masterpiece, highly detailed, architectural photography, hyperrealistic, 8k resolution, octane render, unreal engine 5, global illumination, natural lighting"
    default_negative = "ugly, distorted, blurry, poorly drawn, out of frame, out of focus, bad proportions, watermark, text, signature, disjointed background, unnatural lighting, low resolution"

    generator = torch.Generator(device=device).manual_seed(42)
    
    print(f"Evaluating {len(test_images)} images...")
    
    debug_dir = "eval_debug"
    os.makedirs(debug_dir, exist_ok=True)
    
    for i, img_path in enumerate(tqdm(test_images)):
        try:
            # 1. Chuẩn bị ảnh Ground Truth 512x512
            orig_img = Image.open(img_path).convert("RGB")
            
            w, h = orig_img.size
            min_dim = min(w, h)
            if min_dim < 512:
                orig_img = orig_img.resize((512 * w // min_dim, 512 * h // min_dim), Image.LANCZOS)
                w, h = orig_img.size
            
            left = (w - 512) // 2
            top = (h - 512) // 2
            gt_img = orig_img.crop((left, top, left + 512, top + 512))
            
            # 2. Tạo Input (Canvas rỗng viền) và Mask
            canvas, mask = create_outpainting_input(gt_img)
            
            # 3. Sinh ảnh (Outpainting)
            result_img = pipe(
                prompt=default_prompt,
                negative_prompt=default_negative,
                image=canvas,
                mask_image=mask,
                num_inference_steps=30,
                guidance_scale=7.5,
                generator=generator
            ).images[0]
            
            # Lưu lại để kiểm tra bằng mắt (Visual Inspection)
            gt_img.save(f"{debug_dir}/sample_{i}_gt.png")
            canvas.save(f"{debug_dir}/sample_{i}_canvas.png")
            result_img.save(f"{debug_dir}/sample_{i}_generated.png")
            
            # 4. Tính toán Metrics
            gt_tensor = pil_to_tensor(gt_img, device)
            res_tensor = pil_to_tensor(result_img, device)
            
            val_ssim = ssim(res_tensor, gt_tensor).item()
            val_psnr = psnr(res_tensor, gt_tensor).item()
            
            # LPIPS yêu cầu input trong dải [-1, 1] thay vì [0, 1]
            gt_tensor_lpips = gt_tensor * 2 - 1
            res_tensor_lpips = res_tensor * 2 - 1
            val_lpips = lpips(res_tensor_lpips, gt_tensor_lpips).item()
            
            val_clip = calc_clip_score(result_img, default_prompt, clip_model, clip_processor, device)
            
            results.append({
                "image": os.path.basename(img_path),
                "ssim": val_ssim,
                "psnr": val_psnr,
                "lpips": val_lpips,
                "clip_score": val_clip
            })
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            
    # Tổng hợp và lưu kết quả
    if len(results) > 0:
        df = pd.DataFrame(results)
        print("\n=== ĐIỂM SỐ TRUNG BÌNH (AVERAGE METRICS) ===")
        print(df.mean(numeric_only=True))
        
        df.to_csv(output_csv, index=False)
        print(f"\n[+] Kết quả chi tiết đã được lưu vào: {output_csv}")
        print(f"[+] Các ảnh debug (cắt, tạo, gốc) được lưu trong thư mục: {debug_dir}/")
    else:
        print("Không có kết quả nào được tạo ra.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Outpainting Evaluation Script")
    parser.add_argument("--lora", type=str, default="models/lora/vietnam_landscape.safetensors", help="Đường dẫn tới file LoRA (.safetensors)")
    parser.add_argument("--dataset", type=str, default="dataset/train_data/1_vietnam_landscape", help="Thư mục chứa ảnh dùng làm Ground Truth")
    parser.add_argument("--num_samples", type=int, default=5, help="Số lượng ảnh cần đánh giá")
    parser.add_argument("--output", type=str, default="evaluation_results.csv", help="Tên file lưu kết quả (CSV)")
    args = parser.parse_args()
    
    evaluate(args.lora, args.dataset, args.num_samples, args.output)
