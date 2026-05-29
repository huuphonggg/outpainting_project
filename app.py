import gradio as gr
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
import torch
from diffusers import AutoPipelineForInpainting
from transformers import AutoProcessor, AutoModelForCausalLM
import os


PIPE = None


def round_to_multiple(x, base=8):
    return max(base, (x // base) * base)


def load_pipeline():
    global PIPE
    if PIPE is not None:
        return PIPE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = AutoPipelineForInpainting.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=dtype
    )

    try:
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
    except Exception:
        pipe = pipe.to(device)

    PIPE = pipe
    return PIPE


FLORENCE_PROCESSOR = None
FLORENCE_MODEL = None

def load_florence():
    global FLORENCE_PROCESSOR, FLORENCE_MODEL
    if FLORENCE_MODEL is None:
        # Tải mô hình Florence-2 lên CPU để tránh chiếm VRAM của Stable Diffusion
        
        # Bỏ qua yêu cầu cài đặt flash_attn của Florence-2 vì chúng ta đang chạy bằng CPU
        import transformers.dynamic_module_utils
        def custom_check_imports(filename: str):
            return []
        transformers.dynamic_module_utils.check_imports = custom_check_imports
        
        FLORENCE_PROCESSOR = AutoProcessor.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
        FLORENCE_MODEL = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
    return FLORENCE_PROCESSOR, FLORENCE_MODEL

def auto_caption(image):
    if image is None:
        raise gr.Error("Please upload a source image first for AI analysis.")
    
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    processor, model = load_florence()
    
    # Sử dụng prompt chuyên sâu của Florence-2 để lấy Dense Captioning
    task_prompt = "<MORE_DETAILED_CAPTION>"
    
    inputs = processor(text=task_prompt, images=image, return_tensors="pt")
    
    # Florence-2 sinh text
    generated_ids = model.generate(
      input_ids=inputs["input_ids"],
      pixel_values=inputs["pixel_values"],
      max_new_tokens=1024,
      num_beams=3,
    )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    
    parsed_answer = processor.post_process_generation(
        generated_text, 
        task=task_prompt, 
        image_size=(image.width, image.height)
    )
    caption = parsed_answer[task_prompt]
    
    # Kiến trúc Prompt theo chuẩn quốc tế: [Subject] + [Quality Enhancers]
    base_subject = caption
    quality_tags = "masterpiece, highly detailed, architectural photography, hyperrealistic, 8k resolution, octane render, unreal engine 5, global illumination, natural lighting"
    
    enhanced_prompt = f"{base_subject}, {quality_tags}"
    return enhanced_prompt


def resize_canvas_image(image, max_size=1024):
    if image.mode != "RGBA":
        image = image.convert("RGBA")

    w, h = image.size
    scale = min(max_size / max(w, h), 1.0)

    new_w = round_to_multiple(int(w * scale), 8)
    new_h = round_to_multiple(int(h * scale), 8)

    if (new_w, new_h) != (w, h):
        image = image.resize((new_w, new_h), Image.LANCZOS)

    return image


def prepare_image_and_mask_from_padding(image, pad_left, pad_right, pad_top, pad_bottom, blur_radius=24, overlap=16, max_size=1024):
    if image is None:
        raise gr.Error("Please upload an image first.")

    if image.mode != "RGB":
        image = image.convert("RGB")

    orig_w, orig_h = image.size

    new_w = orig_w + pad_left + pad_right
    new_h = orig_h + pad_top + pad_bottom

    # Canvas mới
    canvas = Image.new("RGB", (new_w, new_h), (255, 255, 255))
    canvas.paste(image, (pad_left, pad_top))

    # Mask mới (Trắng là vùng cần AI vẽ thêm, Đen là giữ nguyên)
    mask = Image.new("L", (new_w, new_h), 255)
    
    # Tính vùng ảnh gốc (có thu nhỏ vào trong 1 đoạn 'overlap' để hoà trộn)
    inner_x1 = max(pad_left, pad_left + overlap)
    inner_y1 = max(pad_top, pad_top + overlap)
    inner_x2 = min(pad_left + orig_w, pad_left + orig_w - overlap)
    inner_y2 = min(pad_top + orig_h, pad_top + orig_h - overlap)

    draw = ImageDraw.Draw(mask)
    if inner_x2 > inner_x1 and inner_y2 > inner_y1:
        draw.rectangle([inner_x1, inner_y1, inner_x2, inner_y2], fill=0)
    else:
        draw.rectangle([pad_left, pad_top, pad_left + orig_w, pad_top + orig_h], fill=0)

    # Resize để phù hợp với max_size
    scale = min(max_size / max(new_w, new_h), 1.0)
    final_w = round_to_multiple(int(new_w * scale), 8)
    final_h = round_to_multiple(int(new_h * scale), 8)

    if (final_w, final_h) != (new_w, new_h):
        canvas = canvas.resize((final_w, final_h), Image.LANCZOS)
        mask = mask.resize((final_w, final_h), Image.LANCZOS)

    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    return canvas, mask


def generate_preview_canvas(image, pad_left, pad_right, pad_top, pad_bottom):
    if image is None:
        return None
    if image.mode != "RGB":
        image = image.convert("RGB")
    orig_w, orig_h = image.size

    new_w = orig_w + pad_left + pad_right
    new_h = orig_h + pad_top + pad_bottom
    
    # Nền xám để dễ nhận ra khoảng trống mở rộng
    canvas = Image.new("RGB", (new_w, new_h), (200, 200, 200))
    canvas.paste(image, (pad_left, pad_top))
    
    # Kẻ viền đỏ nét liền bao quanh khu ảnh gốc để dễ ước lượng
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([pad_left, pad_top, pad_left + orig_w, pad_top + orig_h], outline=(255, 50, 50), width=4)
    
    return canvas


def outpaint_from_padding(
    image,
    pad_left,
    pad_right,
    pad_top,
    pad_bottom,
    prompt,
    negative_prompt
):
    # Cố định các thông số
    lora_name = "None"
    steps = 40
    guidance = 8.0
    blur_radius = 24
    overlap = 16
    
    # Cố định seed cho mục đích đánh giá
    seed = 42

    pipe = load_pipeline()

    canvas, mask = prepare_image_and_mask_from_padding(
        image,
        int(pad_left),
        int(pad_right),
        int(pad_top),
        int(pad_bottom),
        blur_radius=int(blur_radius),
        overlap=int(overlap)
    )

    # Xử lý LoRA
    pipe.unload_lora_weights()
    if lora_name != "None":
        lora_path = os.path.join("models", "lora")
        pipe.load_lora_weights(lora_path, weight_name=lora_name)

    generator = torch.Generator(device=pipe.device).manual_seed(int(seed))

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=canvas,
        mask_image=mask,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        generator=generator
    ).images[0]

    # Phục hồi lại kích thước thật của ảnh sau khi đã cộng thêm padding
    # (Vì trong lúc xử lý AI, ảnh bị thu nhỏ lại để vừa max_size=1024)
    orig_w, orig_h = image.size
    new_w = orig_w + int(pad_left) + int(pad_right)
    new_h = orig_h + int(pad_top) + int(pad_bottom)
    
    if result.size != (new_w, new_h):
        result = result.resize((new_w, new_h), Image.LANCZOS)

    return result

def get_lora_list():
    if not os.path.exists("models/lora"): return ["None"]
    loras = [f for f in os.listdir("models/lora") if f.endswith(".safetensors")]
    return ["None"] + loras


default_prompt = (
    "A stunning scene, masterpiece, highly detailed, architectural photography, hyperrealistic, 8k resolution, "
    "octane render, unreal engine 5, global illumination, natural lighting"
)

default_negative = (
    "ugly, distorted, blurry, poorly drawn, out of frame, out of focus, bad proportions, watermark, text, signature, "
    "disjointed background, unnatural lighting, low resolution, duplicate objects, floating objects"
)




with gr.Blocks() as demo:
    gr.Markdown("# Drag-to-Outpaint Demo")
    gr.Markdown(
        "Upload your source image and use the sliders below to expand the padding area for outpainting."
    )

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                type="pil",
                label="Upload Source Image",
                height=300,
            )
            auto_caption_btn = gr.Button("🔍 Auto-Analyze Image with AI", variant="secondary")
            preview_canvas = gr.Image(
                type="pil", 
                label="Padding Estimation (Live Preview)", 
                interactive=False,
                height=300,
            )
            
            with gr.Row():
                pad_left = gr.Slider(0, 1024, value=256, step=8, label="Pad Left")
                pad_right = gr.Slider(0, 1024, value=256, step=8, label="Pad Right")
            with gr.Row():
                pad_top = gr.Slider(0, 1024, value=256, step=8, label="Pad Top")
                pad_bottom = gr.Slider(0, 1024, value=256, step=8, label="Pad Bottom")

            prompt = gr.Textbox(
                value=default_prompt,
                lines=3,
                label="Prompt"
            )

            negative_prompt = gr.Textbox(
                value=default_negative,
                lines=4,
                label="Negative prompt"
            )

        with gr.Column():
            output_image = gr.Image(type="pil", label="Output image")

    run_btn = gr.Button("Generate")

    run_btn.click(
        fn=outpaint_from_padding,
        inputs=[
            input_image,
            pad_left,
            pad_right,
            pad_top,
            pad_bottom,
            prompt,
            negative_prompt
        ],
        outputs=[
            output_image
        ],
    )

    preview_inputs = [input_image, pad_left, pad_right, pad_top, pad_bottom]
    for ctrl in preview_inputs:
        ctrl.change(
            fn=generate_preview_canvas,
            inputs=preview_inputs,
            outputs=preview_canvas,
            show_progress="hidden"
        )
        
    auto_caption_btn.click(
        fn=auto_caption,
        inputs=[input_image],
        outputs=[prompt]
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, allowed_paths=[os.path.abspath(".")])