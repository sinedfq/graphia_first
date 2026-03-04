import cv2
import numpy as np
import os
import math
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from pathlib import Path

# ===== КОНФИГУРАЦИЯ =====
DATASETS = {
    "Естественные": "bossbase",
    "Медицинские": "medical_bmp",
    "Иные": "bossbase_texture"
}
MESSAGE_PATH = "message.txt"
SAMPLE_COUNT = 5  # количество изображений для анализа из каждого набора
OUTPUT_BASE = "analysis_results"
# ========================

os.makedirs(OUTPUT_BASE, exist_ok=True)
all_metrics = []


def extract_bitplane(img, k):
    """Извлечение битовой плоскости (возвращает 0/255)"""
    return ((img >> (k - 1)) & 1) * 255


def embed_message(img, k, bits):
    """Внедрение битов сообщения в k-ю плоскость"""
    flat = img.flatten().copy()
    mask = ~(1 << (k - 1)) & 0xFF
    bits_to_embed = min(len(bits), len(flat))
    for i in range(bits_to_embed):
        flat[i] = (flat[i] & mask) | (bits[i] << (k - 1))
    return flat.reshape(img.shape), bits_to_embed


def calculate_metrics(orig, stego):
    """Расчёт PSNR, MSE, SSIM"""
    mse = np.mean((orig.astype(float) - stego.astype(float)) ** 2)
    psnr = 20 * math.log10(255 / math.sqrt(mse)) if mse else float('inf')
    ssim_val = ssim(orig, stego, data_range=255)
    return psnr, mse, ssim_val

def visualize_bitplanes_after_embedding(orig_img, stego_img, fname, dataset_name, k, output_dir):
    """Визуализация битовых плоскостей ДО и ПОСЛЕ внедрения (для сравнения)"""
    fig, axes = plt.subplots(2, 8, figsize=(20, 5))
    fig.suptitle(f'Битовые плоскости до и после внедрения (k={k}): {dataset_name} / {fname}', fontsize=14)

    for bit_pos in range(1, 9):
        # До внедрения
        plane_orig = extract_bitplane(orig_img, bit_pos)
        axes[0, bit_pos-1].imshow(plane_orig, cmap='gray', vmin=0, vmax=255)
        axes[0, bit_pos-1].set_title(f'Бит {bit_pos}\n(до)', fontsize=9)
        axes[0, bit_pos-1].axis('off')
        
        # После внедрения
        plane_stego = extract_bitplane(stego_img, bit_pos)
        axes[1, bit_pos-1].imshow(plane_stego, cmap='gray', vmin=0, vmax=255)
        color = 'red' if bit_pos == k else 'black'
        axes[1, bit_pos-1].set_title(f'Бит {bit_pos}\n(после)', fontsize=9, color=color)
        axes[1, bit_pos-1].axis('off')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/{dataset_name}_{fname}_bitplanes_k{k}_after.png", dpi=120, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Битовые плоскости после внедрения (k={k}) сохранены")


def visualize_bitplanes(img, fname, dataset_name, output_dir):
    """Пункт (a): Визуализация всех 8 битовых плоскостей"""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(f'Битовые плоскости: {dataset_name} / {fname}', fontsize=16, fontweight='bold')

    for k in range(1, 9):
        ax = axes[(k - 1) // 4, (k - 1) % 4]
        plane = extract_bitplane(img, k)
        ax.imshow(plane, cmap='gray', vmin=0, vmax=255)
        color = 'red' if k <= 3 else ('orange' if k <= 6 else 'black')
        ax.set_title(f'Бит {k}\n{"Младший" if k <= 3 else "Средний" if k <= 6 else "Старший"}',
                     color=color, fontsize=11, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/{dataset_name}_{fname}_bitplanes.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Битовые плоскости сохранены")


def plot_histograms(orig, stego, fname, k, dataset_name, output_dir):
    """Пункт (d): Гистограммы яркости"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Гистограммы яркости: {dataset_name} / {fname} (k={k})', fontsize=14)

    ax1.hist(orig.flatten(), bins=256, range=(0, 255), color='blue', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax1.set_title('Исходное изображение', fontsize=12)
    ax1.set_xlabel('Яркость')
    ax1.set_ylabel('Частота')
    ax1.grid(alpha=0.3)

    ax2.hist(stego.flatten(), bins=256, range=(0, 255), color='red', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax2.set_title(f'Стегано-изображение (k={k})', fontsize=12)
    ax2.set_xlabel('Яркость')
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/{dataset_name}_{fname}_hist_k{k}.png", dpi=150, bbox_inches='tight')
    plt.close()


def analyze_single_image(img_path, fname, dataset_name, message_bits, output_dir):
    """Анализ одного изображения: пункты (a-e) + визуализация после внедрения"""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"  ✗ Ошибка загрузки: {fname}")
        return None

    # (a) Визуализация битовых плоскостей ДО внедрения
    visualize_bitplanes(img, fname, dataset_name, output_dir)

    results = []
    # (c) Внедрение в k=1,2,3
    for k in [1, 2, 3]:
        stego_img, bits_embedded = embed_message(img.copy(), k, message_bits)

        # Метрики качества
        psnr, mse, ssim_val = calculate_metrics(img, stego_img)

        # (d) Гистограммы
        plot_histograms(img, stego_img, fname, k, dataset_name, output_dir)

        # НОВОЕ: Визуализация битовых плоскостей ПОСЛЕ внедрения
        visualize_bitplanes_after_embedding(img, stego_img, fname, dataset_name, k, output_dir)

        # Сохранение стего-изображения
        cv2.imwrite(f"{output_dir}/{dataset_name}_{fname}_k{k}.bmp", stego_img)

        results.append({
            'dataset': dataset_name,
            'image': fname,
            'k': k,
            'PSNR': psnr,
            'MSE': mse,
            'SSIM': ssim_val,
            'bits_embedded': bits_embedded
        })

        print(f"    k={k} → PSNR: {psnr:5.2f} dB | MSE: {mse:7.2f} | SSIM: {ssim_val:.4f}")

    return results


# ===== ЗАГРУЗКА СООБЩЕНИЯ =====
with open(MESSAGE_PATH, 'rb') as f:
    message_data = f.read()
    if len(message_data) < 30000:
        raise ValueError(f"Сообщение слишком маленькое ({len(message_data)} байт). Нужно минимум 30 КБ!")
    bits = np.unpackbits(np.frombuffer(message_data, dtype=np.uint8))
print(f"✓ Загружено сообщение: {len(message_data)} байт ({len(bits)} бит)\n")

# ===== ОСНОВНОЙ ЦИКЛ АНАЛИЗА =====
for dataset_name, folder in DATASETS.items():
    print(f"\n{'=' * 70}")
    print(f"НАБОР: {dataset_name} (папка: {folder})")
    print(f"{'=' * 70}")

    output_dir = f"{OUTPUT_BASE}/{dataset_name}"
    os.makedirs(output_dir, exist_ok=True)

    # Получаем 5 изображений
    image_files = sorted([f for f in os.listdir(folder) if f.endswith('.bmp')])[:SAMPLE_COUNT]

    if not image_files:
        print(f"  ✗ Папка {folder} пуста или не существует!")
        continue

    print(f"Найдено изображений: {len(os.listdir(folder))}. Анализируем первые {SAMPLE_COUNT}:")

    for idx, fname in enumerate(image_files, 1):
        print(f"\n[{idx}/{SAMPLE_COUNT}] Изображение: {fname}")
        img_path = os.path.join(folder, fname)
        metrics = analyze_single_image(img_path, fname, dataset_name, bits, output_dir)
        if metrics:
            all_metrics.extend(metrics)

# ===== ИТОГОВАЯ ТАБЛИЦА (пункт e) =====
print(f"\n{'=' * 90}")
print("ИТОГОВАЯ ТАБЛИЦА МЕТРИК КАЧЕСТВА (усреднено по 5 изображениям)")
print(f"{'=' * 90}")
print(f"{'Набор':<15} | {'Бит (k)':<8} | {'PSNR (dB)':<12} | {'MSE':<12} | {'SSIM':<12}")
print("-" * 90)

for dataset_name in DATASETS.keys():
    for k in [1, 2, 3]:
        subset = [m for m in all_metrics if m['dataset'] == dataset_name and m['k'] == k]
        if subset:
            avg_psnr = np.mean([m['PSNR'] for m in subset])
            avg_mse = np.mean([m['MSE'] for m in subset])
            avg_ssim = np.mean([m['SSIM'] for m in subset])
            print(f"{dataset_name:<15} | {k:<8} | {avg_psnr:>12.2f} | {avg_mse:>12.2f} | {avg_ssim:>12.4f}")

print("=" * 90)

# ===== АНАЛИЗ СТРУКТУРИРОВАННОСТИ БИТОВЫХ ПЛОСКОСТЕЙ (пункт b) =====
print("\n" + "=" * 70)
print("АНАЛИЗ СТРУКТУРИРОВАННОСТИ БИТОВЫХ ПЛОСКОСТЕЙ (визуальная оценка)")
print("=" * 70)
print("Младшие биты (k=1-3):")
print("  • Шумоподобные (случайные точки без узоров) → ХОРОШИЙ контейнер")
print("  • Регулярные структуры (полосы, градиенты) → ПЛОХОЙ контейнер")
print("\nСредние биты (k=4-6):")
print("  • Содержат визуальные детали исходного изображения")
print("  • Внедрение в эти биты создаёт заметные артефакты")
print("=" * 70)

print(f"\n✅ АНАЛИЗ ЗАВЕРШЁН!")
print(f"Результаты сохранены в папке: {OUTPUT_BASE}")
print("\nЧто проверить вручную для отчёта:")
print("  1. Откройте analysis_results/Естественные/*_bitplanes.png")
print("     → Оцените шумоподобность младших битов (красные заголовки)")
print("  2. Сравните analysis_results/Естественные/*_k1.bmp и оригинал")
print("     → Разница должна быть незаметна")
print("  3. Откройте *_hist_k1.png → гистограммы должны почти совпадать")