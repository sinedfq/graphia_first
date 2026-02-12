import cv2
import numpy as np
import os
import math
from skimage.metrics import structural_similarity as ssim
from pathlib import Path


def analyze_dataset(dataset_name, folder, message_bits, results):
    print(f"\n{'=' * 50}")
    print(f"Анализ набора: {dataset_name}")
    print(f"{'=' * 50}")

    image_files = sorted([f for f in os.listdir(folder) if f.endswith('.bmp')])[:5]  # берём 5 для демо

    for fname in image_files:
        img_path = os.path.join(folder, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        for k in [1, 2, 3]:
            # Внедрение
            flat = img.flatten().copy()
            mask = ~(1 << (k - 1)) & 0xFF
            for i in range(min(len(message_bits), len(flat))):
                flat[i] = (flat[i] & mask) | (message_bits[i] << (k - 1))
            stego = flat.reshape(img.shape)

            # Метрики
            mse = np.mean((img.astype(float) - stego.astype(float)) ** 2)
            psnr = 20 * math.log10(255 / math.sqrt(mse)) if mse else float('inf')
            ssim_val = ssim(img, stego, data_range=255)

            results.append({
                'dataset': dataset_name,
                'image': fname,
                'k': k,
                'PSNR': psnr,
                'MSE': mse,
                'SSIM': ssim_val
            })

            print(f"{fname} | k={k} | PSNR: {psnr:5.1f} dB | MSE: {mse:6.1f} | SSIM: {ssim_val:.4f}")

    # Средние значения по набору
    subset = [r for r in results if r['dataset'] == dataset_name and r['k'] == 1]
    if subset:
        avg_psnr = np.mean([r['PSNR'] for r in subset])
        print(f"\n→ Средний PSNR (k=1) для {dataset_name}: {avg_psnr:.1f} dB")


# Загружаем сообщение
with open('message.txt', 'rb') as f:
    bits = np.unpackbits(np.frombuffer(f.read(), dtype=np.uint8))

all_results = []

# Анализируем 3 набора

analyze_dataset("Медицинские", "medical_bmp", bits, all_results)
analyze_dataset("Текстурные", "bossbase", bits, all_results)

# Итоговая таблица
print("\n" + "=" * 70)
print("ИТОГОВАЯ ТАБЛИЦА СРЕДНИХ ЗНАЧЕНИЙ (первые 5 изображений)")
print("=" * 70)
print(f"{'Набор':<15} | {'k=1 (PSNR)':<12} | {'k=2 (PSNR)':<12} | {'k=3 (PSNR)':<12}")
print("-" * 70)

for dataset in ["Естественные", "Медицинские", "Текстурные"]:
    for k in [1, 2, 3]:
        vals = [r['PSNR'] for r in all_results if r['dataset'] == dataset and r['k'] == k]
        avg = np.mean(vals) if vals else 0
        if k == 1:
            row = f"{dataset:<15} | {avg:>12.1f}"
        elif k == 2:
            row += f" | {avg:>12.1f}"
        else:
            row += f" | {avg:>12.1f}"
            print(row)

print("=" * 70)
print("\n✅ Анализ завершён! Результаты готовы для отчёта.")