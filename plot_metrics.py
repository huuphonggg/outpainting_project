import pandas as pd
import matplotlib.pyplot as plt
import os
import textwrap

def plot_evaluation_results(csv_path="evaluation_results.csv", output_path="evaluation_charts.png"):
    if not os.path.exists(csv_path):
        print(f"File {csv_path} không tồn tại. Vui lòng chạy evaluate_lora.py trước.")
        return

    # Đọc dữ liệu
    df = pd.read_csv(csv_path)
    
    if df.empty:
        print("File CSV trống không có dữ liệu.")
        return

    # Rút gọn tên ảnh để hiển thị đẹp hơn trên trục X
    # Ví dụ: "sunrise_Vietnam_000037.jpg" -> "sunrise_..."
    def shorten_label(name, max_len=15):
        name = name.replace(".jpg", "")
        if len(name) > max_len:
            return name[:max_len-3] + "..."
        return name
        
    short_labels = [shorten_label(img) for img in df['image']]

    # Thiết lập lưới biểu đồ 2x2
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Kết Quả Đánh Giá Mô Hình LoRA', fontsize=20, fontweight='bold', y=0.95)

    # 1. SSIM (Càng gần 1 càng tốt)
    axs[0, 0].bar(short_labels, df['ssim'], color='skyblue', edgecolor='black')
    axs[0, 0].set_title('SSIM (Structural Similarity) \nCao hơn là tốt hơn', fontsize=14)
    axs[0, 0].set_ylabel('Score')
    axs[0, 0].set_ylim(0, max(df['ssim']) * 1.2)
    axs[0, 0].tick_params(axis='x', rotation=45)

    # 2. PSNR (Càng cao càng tốt)
    axs[0, 1].bar(short_labels, df['psnr'], color='lightgreen', edgecolor='black')
    axs[0, 1].set_title('PSNR (Peak Signal-to-Noise Ratio) \nCao hơn là tốt hơn', fontsize=14)
    axs[0, 1].set_ylabel('dB')
    axs[0, 1].set_ylim(0, max(df['psnr']) * 1.2)
    axs[0, 1].tick_params(axis='x', rotation=45)

    # 3. LPIPS (Càng thấp càng tốt)
    axs[1, 0].bar(short_labels, df['lpips'], color='salmon', edgecolor='black')
    axs[1, 0].set_title('LPIPS (Perceptual Distance) \nThấp hơn là tốt hơn', fontsize=14)
    axs[1, 0].set_ylabel('Distance')
    axs[1, 0].set_ylim(0, max(df['lpips']) * 1.2)
    axs[1, 0].tick_params(axis='x', rotation=45)

    # 4. CLIP Score (Càng cao càng tốt)
    axs[1, 1].bar(short_labels, df['clip_score'], color='plum', edgecolor='black')
    axs[1, 1].set_title('CLIP Score (Text-Image Alignment) \nCao hơn là tốt hơn', fontsize=14)
    axs[1, 1].set_ylabel('Score')
    axs[1, 1].set_ylim(0, max(df['clip_score']) * 1.2)
    axs[1, 1].tick_params(axis='x', rotation=45)

    # Hiển thị số liệu thực tế trên đầu mỗi cột
    for ax, metric in zip([axs[0,0], axs[0,1], axs[1,0], axs[1,1]], ['ssim', 'psnr', 'lpips', 'clip_score']):
        for i, v in enumerate(df[metric]):
            ax.text(i, v + (max(df[metric]) * 0.02), f"{v:.2f}", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout(pad=3.0)
    
    # Lưu biểu đồ
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Đã xuất biểu đồ thành công tại: {output_path}")

if __name__ == "__main__":
    plot_evaluation_results()
