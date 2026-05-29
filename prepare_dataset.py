import os
import shutil
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForCausalLM
from unittest.mock import patch
from transformers.dynamic_module_utils import get_imports

def fixed_get_imports(filename: str | os.PathLike) -> list[str]:
    """Bypass bắt buộc cài flash_attn của Florence-2"""
    if not str(filename).endswith("modeling_florence2.py"):
        return get_imports(filename)
    imports = get_imports(filename)
    if "flash_attn" in imports:
        imports.remove("flash_attn")
    return imports

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN VÀ THAM SỐ
# ==========================================
INPUT_DIR = "dataset/train_data/viet_phong_canh/images/phong_canh"
OUTPUT_DIR = "dataset/train_data/1_vietnam_landscape"
MODEL_ID = "microsoft/Florence-2-base"

def format_location_name(dirname):
    """Đổi 'Hoi_An_ancient_town' thành 'Hoi An ancient town'"""
    return dirname.replace("_", " ")

def generate_caption(image_path, processor, model, device, location_name):
    """Sử dụng Florence-2 để sinh mô tả cực kỳ chi tiết cho ảnh"""
    try:
        image = Image.open(image_path).convert("RGB")
        task_prompt = "<MORE_DETAILED_CAPTION>"
        inputs = processor(text=task_prompt, images=image, return_tensors="pt").to(device, torch.float16 if device == "cuda" else torch.float32)
        
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            early_stopping=False,
            do_sample=False,
            num_beams=3,
        )
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = processor.post_process_generation(
            generated_text, 
            task=task_prompt, 
            image_size=(image.width, image.height)
        )
        caption = parsed_answer[task_prompt]
        
        # Thêm từ khóa địa danh và từ khóa chung cho toàn bộ ảnh
        final_caption = f"{location_name}, vietnam landscape, {caption}"
        return final_caption
    except Exception as e:
        print(f"\n[Lỗi] Không thể sinh caption cho {image_path}: {e}")
        return f"{location_name}, vietnam landscape"

def main():
    print("🚀 Bắt đầu quá trình chuẩn bị Dataset...")
    
    # 1. Tạo thư mục output chuẩn Kohya-ss
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 2. Tải mô hình Florence-2
    print(f"📥 Đang tải model {MODEL_ID} vào GPU...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    
    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        with patch("transformers.dynamic_module_utils.get_imports", fixed_get_imports):
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch_dtype, trust_remote_code=True).to(device)
        print("✅ Đã tải model thành công!")
    except Exception as e:
        print(f"❌ Lỗi tải model: {e}")
        return

    # 3. Lấy danh sách toàn bộ ảnh từ các thư mục con
    image_tasks = []
    if not os.path.exists(INPUT_DIR):
        print(f"❌ Không tìm thấy thư mục: {INPUT_DIR}")
        return
        
    for root, _, files in os.walk(INPUT_DIR):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                input_path = os.path.join(root, file)
                
                # Lấy tên thư mục ngay chứa ảnh làm thông tin địa danh
                location_dir = os.path.basename(root)
                location_name = format_location_name(location_dir)
                
                # Tạo tên file mới tránh trùng lặp giữa các thư mục
                new_filename = f"{location_dir}_{file}"
                output_image_path = os.path.join(OUTPUT_DIR, new_filename)
                output_txt_path = os.path.join(OUTPUT_DIR, f"{os.path.splitext(new_filename)[0]}.txt")
                
                image_tasks.append({
                    "input_path": input_path,
                    "output_image_path": output_image_path,
                    "output_txt_path": output_txt_path,
                    "location_name": location_name
                })
    
    total_images = len(image_tasks)
    print(f"📸 Tìm thấy tổng cộng {total_images} ảnh. Bắt đầu xử lý...")
    
    # 4. Quá trình xử lý (Copy và Caption)
    for task in tqdm(image_tasks, desc="Đang xử lý ảnh và Caption", unit="ảnh"):
        # Copy ảnh
        if not os.path.exists(task["output_image_path"]):
            shutil.copy2(task["input_path"], task["output_image_path"])
        
        # Sinh caption và lưu file .txt (nếu chưa có)
        # Việc kiểm tra này giúp bạn có thể dừng script giữa chừng và chạy lại mà không phải caption lại từ đầu
        if not os.path.exists(task["output_txt_path"]):
            caption = generate_caption(task["input_path"], processor, model, device, task["location_name"])
            with open(task["output_txt_path"], "w", encoding="utf-8") as f:
                f.write(caption)

    print("\n🎉 Hoàn tất! Tất cả ảnh và caption đã nằm trong:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
