# Report: Architectural Outpainting for Vietnamese Landscapes using Stable Diffusion and LoRA

## Chapter 1: Introduction

### 1.1 Context & Motivation
Việc mở rộng ảnh (Outpainting) là một thách thức lớn trong lĩnh vực Computer Vision, đặc biệt khi yêu cầu AI phải tự động sinh ra bối cảnh mới liền mạch với ảnh gốc. Đối với phong cảnh và kiến trúc mang đậm bản sắc văn hóa như của Việt Nam (ví dụ: Chùa Một Cột, ruộng bậc thang), các mô hình sinh ảnh (Generative AI) tiêu chuẩn thường gặp khó khăn trong việc giữ đúng cấu trúc và phong cách đặc trưng do thiếu hụt dữ liệu huấn luyện cục bộ. Dự án này được thực hiện nhằm giải quyết vấn đề đó bằng cách kết hợp kỹ thuật Outpainting tiên tiến với các mô hình tinh chỉnh (LoRA) chuyên biệt, giúp tái tạo và mở rộng các bức ảnh kiến trúc Việt Nam một cách chân thực nhất.

### 1.2 Related Work
*   **Generative AI và Inpainting/Outpainting:** Các nghiên cứu trước đây thường sử dụng GAN hoặc Stable Diffusion bản gốc để mở rộng ảnh. Tuy nhiên, chúng thường sinh ra các chi tiết ngoại lai, không khớp với phong cách kiến trúc bản địa.
*   **Low-Rank Adaptation (LoRA):** Các nghiên cứu gần đây ứng dụng LoRA để "dạy" nhanh cho mô hình lớn những phong cách mới (Fine-tuning) với chi phí tính toán thấp. Dự án của chúng ta kế thừa phương pháp này để đưa dữ liệu kiến trúc Việt Nam vào mô hình.
*   **Auto-captioning (Florence-2):** Thay vì yêu cầu người dùng tự viết prompt phức tạp, một số công trình tích hợp mô hình Vision-Language để tự động mô tả ảnh. Chúng ta ứng dụng Microsoft Florence-2 để tối ưu hóa đầu vào cho Stable Diffusion.

### 1.3 Objectives
*   Xây dựng một hệ thống Outpainting hoàn chỉnh, cho phép mở rộng ảnh 360 độ (padding các hướng).
*   Huấn luyện và tích hợp thành công mô hình LoRA chuyên biệt cho phong cảnh/kiến trúc Việt Nam.
*   Tự động hóa quá trình tạo Prompt thông qua mô hình AI phân tích ảnh (Florence-2).
*   Đóng gói hệ thống thành một ứng dụng Web (Gradio) dễ sử dụng, có thể chạy mượt mà ngay cả trên phần cứng giới hạn (VRAM 4GB).

### 1.4 Expected outcomes
*   Một ứng dụng Web hoàn thiện với giao diện trực quan.
*   Các file mô hình LoRA (`vietnam_landscape.safetensors`, `chuamotcot`, v.v.) đạt chất lượng cao.
*   Hệ thống đánh giá tự động sinh ra các số liệu đo lường định lượng (SSIM, PSNR, LPIPS, CLIP Score) và biểu đồ trực quan.

---

## Chapter 2: Methodology

### 2.1 System Overview and Web Architecture
Hệ thống được thiết kế theo kiến trúc tích hợp nguyên khối (Monolithic) nhưng phân lớp rõ ràng bằng Python. Giao diện người dùng được xây dựng bằng framework Gradio, giao tiếp trực tiếp với AI Engine (PyTorch, Diffusers) ở backend. Khác với thiết kế Client-Server truyền thống, việc gói gọn trong Gradio giúp tối ưu hóa luồng dữ liệu hình ảnh (tránh độ trễ mạng) và quản lý bộ nhớ VRAM hiệu quả bằng kỹ thuật `cpu_offload`.

### 2.2 Requirement Analysis and Use Case Modeling
#### 2.2.1 Functional Requirements
*   Người dùng có thể tải ảnh lên và chỉnh sửa kích thước mở rộng (Pad Left, Right, Top, Bottom).
*   Hệ thống có nút "Auto-Analyze" tự động phân tích ảnh và sinh prompt.
*   Hỗ trợ chuyển đổi qua lại giữa các mô hình LoRA.
*   Giao diện cho phép tinh chỉnh các thông số ẩn (nếu cần) hoặc chạy bằng Seed cố định/ngẫu nhiên.
#### 2.2.2 Non-Functional Requirements
*   **Performance:** Có thể chạy được trên GPU có VRAM thấp (tối ưu bằng Attention Slicing).
*   **Usability:** Giao diện tối giản, ẩn đi các thông số kỹ thuật phức tạp (Steps, CFG Scale) để thân thiện với người dùng cuối.
#### 2.2.3 Use Case Modeling
*   **User:** Upload Image -> (Optional) Auto-caption -> Adjust Padding -> Generate Image.
*   **Researcher/Developer:** Chạy script `evaluate_lora.py` -> Đánh giá số liệu -> Xuất biểu đồ.

### 2.3 Web Interaction Flow and Business Logic
#### 2.3.1 User Interaction Activity Flow
1. Người dùng truy cập giao diện web cục bộ.
2. Nạp ảnh đầu vào. Hệ thống hiển thị Canvas Preview (có viền xám).
3. Người dùng yêu cầu phân tích ảnh. Florence-2 model chạy trên CPU để không lấn chiếm VRAM, trả về Dense Caption.
4. Người dùng bấm Generate. Stable Diffusion Pipeline nạp LoRA (nếu có), xử lý ảnh qua các bước nhiễu và trả về kết quả.

### 2.4 Data Design
Dữ liệu trong dự án được tổ chức thành hệ thống thư mục cục bộ thay vì Database quan hệ:
*   `dataset/`: Chứa ảnh gốc để huấn luyện và làm Ground Truth đánh giá.
*   `models/lora/`: Chứa các file trọng số `.safetensors`.
*   `eval_debug/`: Chứa các ảnh trung gian sinh ra trong quá trình đánh giá.

### 2.5 AI Methodology
#### 2.5.1 Base Inpainting Pipeline
Hệ thống sử dụng `runwayml/stable-diffusion-inpainting` làm mô hình nền tảng. Thay vì dùng ảnh chữ nhật bình thường, chúng ta tạo ra một Mask đặc biệt (Màu trắng ở vùng cần vẽ thêm, màu đen ở ảnh gốc) kết hợp với thuật toán Gaussian Blur ở viền (Mask Blur) để tạo sự chuyển tiếp mượt mà.
#### 2.5.2 LoRA Integration
LoRA (Low-Rank Adaptation) được gắn vào các lớp Attention của mạng U-Net trong Stable Diffusion. Điều này giúp hệ thống học được các đường nét ngói cong, cột gỗ của kiến trúc Việt Nam mà không làm thay đổi trọng số gốc của mô hình.
#### 2.5.3 Florence-2 for Auto-Prompting
Để giải quyết vấn đề người dùng không biết cách viết prompt Outpainting, mô hình Florence-2-base được tải lên CPU để chạy tác vụ `<MORE_DETAILED_CAPTION>`, trích xuất bối cảnh gốc và tự động chèn thêm các "Quality Tags" (8k resolution, masterpiece).

---

## Chapter 3: Results

### 3.1 Web Evaluation
#### 3.1.1 Web Integration Evaluation
Việc sử dụng Gradio giúp hệ thống khởi động nhanh và xử lý ảnh mượt mà. Việc chuyển Florence-2 sang CPU và cấu hình `enable_model_cpu_offload()` cho Stable Diffusion đã giúp dự án chạy thành công trên phần cứng giới hạn.
#### 3.1.2 Workflow-Oriented Functional Evaluation
Giao diện đã được tinh gọn (ẩn các thanh trượt Steps, Guidance, Seed) thành cấu hình hard-code, giúp Workflow của người dùng trở nên liền mạch từ lúc nạp ảnh đến lúc nhận kết quả.
#### 3.1.3 Limitations and Discussion
Do cấu trúc Gradio chạy local, hệ thống hiện chưa hỗ trợ nhiều người dùng truy cập cùng lúc (Concurrency). Quá trình render ảnh vẫn mất một khoảng thời gian nhất định phụ thuộc vào GPU.

### 3.2 Model Evaluation
#### 3.2.1 LoRA Model Accuracy & Visual Inspection
Kết quả Visual Grid cho thấy mô hình LoRA giữ được đặc trưng kiến trúc (mái ngói, họa tiết) tốt hơn hẳn so với Baseline. Đường ghép nối (seam) được xử lý mượt mà nhờ hệ số Mask Blur = 24.
#### 3.2.2 Quantitative Metrics
Đánh giá trên tập test 5 ảnh qua script `evaluate_lora.py` cho kết quả:
*   **CLIP Score (~24.0):** Rất tốt. Mô hình tuân thủ tuyệt đối prompt đưa ra, tái hiện đúng bối cảnh Việt Nam.
*   **SSIM (~0.37) & PSNR (~10.5 dB):** Ở mức thấp/trung bình. Tuy nhiên, điều này được biện luận là đặc tính tự nhiên của Outpainting, vì AI sáng tạo ra cấu trúc pixel hoàn toàn mới chứ không khôi phục lại pixel gốc.
*   **LPIPS (~0.63):** Còn độ lệch thị giác nhất định ở phần viền, cần cải thiện thêm bằng cách tăng số lượng ảnh huấn luyện.

---

## Chapter 4: Conclusion

### 4.1 Conclusion
Dự án đã xây dựng thành công một nền tảng Web-AI hoàn chỉnh cho tác vụ Outpainting kiến trúc Việt Nam. Điểm đột phá của dự án nằm ở sự kết hợp mượt mà giữa mô hình Stable Diffusion Inpainting, thẻ LoRA chuyên biệt, và công cụ tự động phân tích ảnh Florence-2. Hệ thống đã giải quyết được cả hai bài toán: (1) Tính cá nhân hóa/bản địa hóa thông qua LoRA và (2) Tính thân thiện với người dùng thông qua giao diện tự động.

### 4.2 Future work
*   **Cải thiện chất lượng dữ liệu:** Mở rộng dataset huấn luyện LoRA cho nhiều địa danh khác nhau (Phố cổ Hội An, Cố đô Huế) để giảm chỉ số LPIPS.
*   **Nâng cấp Web Architecture:** Chuyển đổi từ Gradio sang kiến trúc Frontend (Next.js/React) + Backend (FastAPI) để hỗ trợ nhiều người dùng đồng thời.
*   **Xử lý hậu kỳ (Post-processing):** Áp dụng thuật toán Color Matching để cân bằng ánh sáng hoàn hảo giữa vùng ảnh gốc và vùng sinh ra.
