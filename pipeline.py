import torch
from PIL import Image, ImageDraw, ImageFilter
from diffusers import AutoPipelineForInpainting

def run_outpainting_pipeline():
    # 1. Khởi tạo thiết bị và tải mô hình
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print("Loading model...")
    # Lưu ý: SD 1.5 Inpainting hoạt động tốt nhất ở kích thước 512x512!
    pipe = AutoPipelineForInpainting.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=dtype,
        variant="fp16" if torch.cuda.is_available() else None
    ).to(device)

    # Tiết kiệm VRAM nếu cần
    # pipe.enable_model_cpu_offload()

    print("Processing input image and creating mask...")
    # 2. Xử lý ảnh đầu vào (Để test, bạn thay bằng Image.open("anh_cua_ban.jpg").convert("RGB"))
    # Giả định ảnh gốc của bạn; vì SD1.5 tối ưu ở 512, chúng ta sẽ bắt đầu từ ảnh nhỏ (ví dụ 256x256)
    # rồi thiết lập padding để tổng bức ảnh là 512x512.
    original_img = Image.new("RGB", (256, 256), color=(60, 100, 150))
    
    # Kích thước khung mới: 512x512 (Pad thêm mỗi cạnh 128 pixel)
    padding = 128
    new_w, new_h = 512, 512

    # Tạo khung nền mới (để trống ban đầu màu đen)
    canvas = Image.new("RGB", (new_w, new_h), (0, 0, 0))
    canvas.paste(original_img, (padding, padding))

    # 3. Tính toán mask
    # - Vùng màu TÍM/ĐEN (0) trên mask: Báo model LÀ KHÔNG ĐƯỢC VẼ (giữ nguyên ảnh gốc).
    # - Vùng màu TRẮNG (255) trên mask: Báo model VẼ TRÈN LÊN.
    mask = Image.new("L", (new_w, new_h), 255)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(
        [(padding, padding), (padding + 256 - 1, padding + 256 - 1)],
        fill=0
    )
    
    # (Tuỳ chọn) Làm mờ nhẹ vùng viền mask giúp blend màu mượt hơn giữa ảnh cũ và ảnh tạo mới
    mask = mask.filter(ImageFilter.GaussianBlur(radius=8))

    # 4. Chạy mô hình
    prompt = "a photorealistic natural landscape, high quality, cohesive, detailed background"
    negative_prompt = "duplicate heads, extra limbs, bad framing, text, artifact, out of frame"

    print("Generating outpaint image...")
    # Lưu ý generator chỉ để đảm bảo kết quả có thể tái tạo.
    generator = torch.Generator(device=device).manual_seed(42)

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=canvas,
        mask_image=mask,
        num_inference_steps=30,
        guidance_scale=7.5,
        generator=generator,
    ).images[0]

    # 5. Lưu kết quả
    canvas.save("1_canvas_debug.png")
    mask.save("2_mask_debug.png")
    result.save("3_outpainting_result.png")
    print("Done! Please check the debug files and result.")

if __name__ == "__main__":
    run_outpainting_pipeline()
