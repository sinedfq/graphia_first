import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
import math

# ===== НАСТРОЙКИ =====
DATASET_PATH = "bossbase"  # папка с .bmp файлами
MESSAGE_PATH = "message.txt"  # ваше сообщение 30+ КБ
OUTPUT_DIR = "results_boss"  # куда сохранять результаты
SAMPLE_IMAGES = ["1.bmp", "10.bmp", "50.bmp", "100.bmp", "200.bmp"]  # 5 примеров
# ===================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_bitplane(img, k):
    bit = k - 1
    return ((img >> bit) & 1) * 255


def embed_message(img, k, bits):
    flat = img.flatten()
    mask = ~(1 << (k - 1)) & 0xFF
    bits_to_embed = min(len(bits), len(flat))
    for i in range(bits_to_embed):
        flat[i] = (flat[i] & mask) | (bits[i] << (k - 1))
    return flat.reshape(img.shape), bits_to_embed


def calculate_metrics(orig, stego):
    mse = np.mean((orig.astype(float) - stego.astype(float)) ** 2)
    psnr = 20 * math.log10(255 / math.sqrt(mse)) if mse else float('inf')
    ssim_val = ssim(orig, stego, data_range=255)
    return psnr, mse, ssim_val


def plot_bitplanes(img, filename, output_dir):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for k in range(1, 9):
        ax = axes[(k - 1) // 4, (k - 1) % 4]
        plane = extract_bitplane(img, k)
        ax.imshow(plane, cmap='gray')
        ax.set_title(f'Бит {k}', fontsize=10, color='red' if k <= 3 else 'black')
        ax.axis('off')
    plt.suptitle(f'Битовые плоскости: {filename}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{filename}_planes.png", dpi=100)
    plt.close()


def plot_histograms(orig, stego, filename, k, output_dir):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(orig.flatten(), bins=256, color='blue', alpha=0.7)
    plt.title('Исходное')
    plt.subplot(1, 2, 2)
    plt.hist(stego.flatten(), bins=256, color='red', alpha=0.7)
    plt.title(f'После внедрения (k={k})')
    plt.suptitle(f'Гистограммы: {filename}')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{filename}_hist_k{k}.png", dpi=100)
    plt.close()


# Загружаем сообщение
with open(MESSAGE_PATH, 'rb') as f:
    bits = np.unpackbits(np.frombuffer(f.read(), dtype=np.uint8))

print("🔍 Анализ 5 изображений из BOSSbase...")
all_metrics = []

for fname in SAMPLE_IMAGES:
    img_path = f"{DATASET_PATH}/{fname}"
    if not os.path.exists(img_path):
        print(f"⚠ Пропущено (нет файла): {fname}")
        continue

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    # 1. Визуализация битовых плоскостей
    plot_bitplanes(img, fname, OUTPUT_DIR)
    print(f"✓ Битовые плоскости: {fname}")

    # 2. Внедрение в k=1,2,3 + метрики
    for k in [1, 2, 3]:
        stego_img, bits_embedded = embed_message(img.copy(), k, bits)
        psnr, mse, ssim_val = calculate_metrics(img, stego_img)

        # Сохраняем стего-изображение
        cv2.imwrite(f"{OUTPUT_DIR}/{fname}_k{k}.bmp", stego_img)

        # Гистограммы
        plot_histograms(img, stego_img, fname, k, OUTPUT_DIR)

        # Сохраняем метрики
        all_metrics.append({
            'image': fname,
            'k': k,
            'PSNR': psnr,
            'MSE': mse,
            'SSIM': ssim_val,
            'bits': bits_embedded
        })

        print(f"  k={k} → PSNR: {psnr:.1f} dB | MSE: {mse:.1f} | SSIM: {ssim_val:.4f}")

# Выводим таблицу метрик
print("\n" + "=" * 60)
print("ТАБЛИЦА МЕТРИК КАЧЕСТВА")
print("=" * 60)
print(f"{'Изображение':<12} | {'k':<3} | {'PSNR (dB)':<10} | {'MSE':<8} | {'SSIM':<8}")
print("-" * 60)
for m in all_metrics:
    print(f"{m['image']:<12} | {m['k']:<3} | {m['PSNR']:>10.2f} | {m['MSE']:>8.2f} | {m['SSIM']:>8.4f}")
print("=" * 60)

print(f"\n✅ Готово! Все результаты в папке: {OUTPUT_DIR}")
print("👉 Откройте эту папку и посмотрите:")
print("   • *_planes.png   — битовые плоскости (красные = младшие биты)")
print("   • *_k1.bmp       — стего-изображения")
print("   • *_hist_k*.png  — гистограммы")