import os
import glob
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
import transformers.dynamic_module_utils

def custom_check_imports(filename: str):
    return []
transformers.dynamic_module_utils.check_imports = custom_check_imports

# --- CONFIGURATION ---
OUTPUT_DIR = "dataset/train_data/sampled_seg_pred"
TRIGGER_WORD = "european_architecture"
IMAGE_SIZE = 512

def process_and_caption_images(img_dir, trigger_word):
    print(f"==================================================")
    print(f" BẮT ĐẦU XỬ LÝ VÀ GẮN NHÃN (AUTO-CAPTION) DATASET ")
    print(f"==================================================")
    
    # 1. Kiểm tra ảnh
    images = glob.glob(f"{img_dir}/*.*")
    image_files = [f for f in images if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    
    if not image_files:
        print(f"[!] Lỗi: Không tìm thấy ảnh nào trong thư mục '{img_dir}'.")
        print(f"-> Vui lòng lên Google tải thủ công khoảng 10-20 ảnh Chùa Một Cột và copy vào thư mục này trước khi chạy script.")
        return

    print(f"[1] Đã tìm thấy {len(image_files)} ảnh. Đang tiến hành Resize (512x512) và Gắn Nhãn AI (Florence-2)...")
    
    # Load mô hình Florence-2
    processor = AutoProcessor.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
    
    # Ép sử dụng CPU để tránh tràn VRAM (OOM) trên card 4GB
    device = "cpu"
    model = model.to(device)
    
    for i, img_path in enumerate(image_files):
        try:
            # Xử lý Cắt / Đổi kích thước ảnh
            image = Image.open(img_path).convert('RGB')
            w, h = image.size
            min_dim = min(w, h)
            left = (w - min_dim) / 2
            top = (h - min_dim) / 2
            right = (w + min_dim) / 2
            bottom = (h + min_dim) / 2
            
            img_cropped = image.crop((left, top, right, bottom))
            img_resized = img_cropped.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
            
            # Ghi đè lại ảnh đã crop (để train cho chuẩn)
            new_ext_path = os.path.splitext(img_path)[0] + ".jpg" # Đảm bảo đuôi jpg
            img_resized.save(new_ext_path)
            
            # Nếu khác tên thì xoá file gốc
            if new_ext_path != img_path:
                os.remove(img_path)
            
            # Dùng Florence-2 để Caption
            task_prompt = "<MORE_DETAILED_CAPTION>"
            inputs = processor(text=task_prompt, images=img_resized, return_tensors="pt").to(device)
            out_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3
            )
            generated_text = processor.batch_decode(out_ids, skip_special_tokens=False)[0]
            parsed_answer = processor.post_process_generation(generated_text, task=task_prompt, image_size=(IMAGE_SIZE, IMAGE_SIZE))
            caption = parsed_answer[task_prompt]
            
            # Ghép trigger word
            final_caption = f"{trigger_word}, {caption}"
            
            # Đuôi txt phải cùng tên với file ảnh chuẩn Kohya
            txt_path = new_ext_path.replace(".jpg", ".txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(final_caption)
                
            print(f"[{i+1}/{len(image_files)}] Đã xử lý '{os.path.basename(new_ext_path)}' -> {final_caption}")
        except Exception as e:
            print(f"[!] Lỗi khi xử lý ảnh {img_path}: {e}")

    print("--- HOÀN TẤT: BỘ DATASET ĐÃ SẴN SÀNG CHO KOHYA ---")

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    process_and_caption_images(OUTPUT_DIR, TRIGGER_WORD)
