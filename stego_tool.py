import cv2
import numpy as np
import os
import sys
import math
from pathlib import Path
from scipy import stats
from skimage.metrics import structural_similarity as ssim


# ===== КОНФИГУРАЦИЯ НАБОРОВ =====
DATASETS = {
    "Естественные": "bossbase",
    "Медицинские": "medical_bmp",
    "Иные": "bossbase_texture"
}
OUTPUT_BASE = "bitplane_results"
os.makedirs(OUTPUT_BASE, exist_ok=True)
os.makedirs(f"{OUTPUT_BASE}/plots", exist_ok=True)


def extract_bitplane(image_path, k, output_path):
    """Извлечение k-й битовой плоскости (k=1..8)"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Ошибка: не удалось загрузить {image_path}")
        return False

    bit = k - 1
    plane = ((img >> bit) & 1) * 255
    cv2.imwrite(output_path, plane.astype(np.uint8))
    print(f"✓ Битовая плоскость {k} сохранена: {output_path}")
    return True


def embed_message(image_path, k, message_path, output_path):
    """Внедрение сообщения в k-ю битовую плоскость"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Ошибка: не удалось загрузить {image_path}")
        return 0

    with open(message_path, 'rb') as f:
        data = f.read()

    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    total_pixels = img.shape[0] * img.shape[1]
    bits_to_embed = min(len(bits), total_pixels)

    flat = img.flatten()
    mask = ~(1 << (k - 1)) & 0xFF

    for i in range(bits_to_embed):
        flat[i] = (flat[i] & mask) | (bits[i] << (k - 1))

    stego = flat.reshape(img.shape)
    cv2.imwrite(output_path, stego)
    print(f"✓ Внедрено {bits_to_embed} бит в плоскость {k}")
    print(f"  Сохранено: {output_path}")
    return bits_to_embed


def embed_test_data(image_path, k, num_bits=None):
    """Внедрение тестовых данных для исследования (возвращает стего и метрики)"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, 0, 0
    
    h, w = img.shape
    capacity = h * w  # Максимальная ёмкость для одной битовой плоскости
    bits_to_embed = num_bits if num_bits is not None else capacity
    
    # Генерируем случайные биты
    test_bits = np.random.randint(0, 2, min(bits_to_embed, capacity), dtype=np.uint8)
    
    flat = img.flatten().copy()
    mask = ~(1 << (k - 1)) & 0xFF
    
    for i in range(len(test_bits)):
        flat[i] = (flat[i] & mask) | (test_bits[i] << (k - 1))
    
    stego = flat.reshape(img.shape)
    
    # Расчёт PSNR
    mse = np.mean((img.astype(float) - stego.astype(float)) ** 2)
    psnr = 20 * math.log10(255 / math.sqrt(mse)) if mse > 0 else float('inf')
    
    return stego, len(test_bits), psnr


def extract_message(image_path, k, output_path, max_bytes=10000):
    """Извлечение сообщения из k-й битовой плоскости"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Ошибка: не удалось загрузить {image_path}")
        return 0

    flat = img.flatten()
    bits = ((flat & (1 << (k - 1))) >> (k - 1))[:max_bytes * 8]

    bytes_count = len(bits) // 8
    recovered = np.packbits(bits[:bytes_count * 8])

    with open(output_path, 'wb') as f:
        f.write(recovered.tobytes())

    print(f"✓ Извлечено {bytes_count} байт в {output_path}")
    return bytes_count


def calculate_metrics(original_path, stego_path):
    """Расчёт PSNR, MSE, SSIM"""
    orig = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
    stego = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE)
    
    if orig is None or stego is None:
        return 0, 0, 0

    mse = np.mean((orig.astype(float) - stego.astype(float)) ** 2)
    psnr = 20 * math.log10(255 / math.sqrt(mse)) if mse > 0 else float('inf')
    ssim_val = ssim(orig, stego, data_range=255)

    print(f"\nМетрики качества:")
    print(f"  PSNR: {psnr:.2f} dB")
    print(f"  MSE:  {mse:.2f}")
    print(f"  SSIM: {ssim_val:.4f}")
    return psnr, mse, ssim_val


def calculate_confidence_interval(values, alpha=0.05):
    """Расчёт 95% доверительного интервала"""
    n = len(values)
    if n < 2:
        mean = np.mean(values) if values else 0
        return mean, mean, mean
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    t_val = stats.t.ppf(1 - alpha/2, n - 1)
    margin = t_val * std / math.sqrt(n)
    return mean, mean - margin, mean + margin


def run_research_part(k_plane=1, sample_size=10):
    """
    Исследовательская часть: анализ ёмкости и PSNR по наборам данных
    k_plane: битовая плоскость для анализа (1-8)
    sample_size: количество изображений для обработки из каждого набора
    """
    print("\n" + "="*80)
    print(f"ИССЛЕДОВАТЕЛЬСКАЯ ЧАСТЬ: Битовые плоскости (k={k_plane})")
    print("="*80)
    
    results = {}
    
    for ds_name, folder in DATASETS.items():
        print(f"\n📁 Набор: {ds_name}")
        print("-" * 60)
        
        if not os.path.exists(folder):
            print(f"  ⚠️ Папка '{folder}' не найдена")
            results[ds_name] = {'capacity': [], 'psnr': [], 'processed': 0}
            continue
        
        # Сбор файлов
        files = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.bmp', '.png'))])
        files = files[:sample_size]  # Ограничиваем выборку
        
        if not files:
            print(f"  ⚠️ Изображения не найдены")
            results[ds_name] = {'capacity': [], 'psnr': [], 'processed': 0}
            continue
        
        capacities = []
        psnr_values = []
        
        for idx, fname in enumerate(files, 1):
            img_path = os.path.join(folder, fname)
            
            # Тестовое внедрение
            stego, embedded_bits, psnr = embed_test_data(img_path, k_plane)
            
            if stego is not None:
                h, w = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).shape
                capacity = h * w  # Ёмкость одной битовой плоскости
                
                capacities.append(capacity)
                psnr_values.append(psnr)
                
                if idx <= 3:  # Вывод первых 3 для наглядности
                    print(f"  [{idx}] {fname:20s} | ёмкость: {capacity:6d} | PSNR: {psnr:.2f} dB")
        
        # 🔽 СТАТИСТИКА ПО НАБОРУ
        if capacities:
            max_cap = max(capacities)
            mean_cap = np.mean(capacities)
            std_cap = np.std(capacities, ddof=1) if len(capacities) > 1 else 0
            
            mean_psnr = np.mean(psnr_values)
            ci = calculate_confidence_interval(psnr_values)
            std_psnr = np.std(psnr_values, ddof=1) if len(psnr_values) > 1 else 0
            
            print(f"\n  📊 Статистика по набору '{ds_name}':")
            print(f"     💾 Ёмкость (бит):")
            print(f"        макс: {max_cap:8d} | ср: {mean_cap:8.0f} ± {std_cap:.0f}")
            print(f"     📈 PSNR (dB):")
            print(f"        {mean_psnr:.4f} ± {std_psnr:.3f} dB  [95% ДИ: {ci[1]:.4f} – {ci[2]:.4f}]")
            
            results[ds_name] = {
                'capacity': capacities,
                'psnr': psnr_values,
                'processed': len(capacities),
                'max_capacity': max_cap,
                'mean_capacity': mean_cap,
                'mean_psnr': mean_psnr,
                'std_psnr': std_psnr,
                'ci_psnr': ci
            }
        else:
            print(f"  ❌ Нет данных для анализа")
            results[ds_name] = {'capacity': [], 'psnr': [], 'processed': 0}
    
    # 🔽 СВОДНЫЙ ВЫВОД ПО ВСЕМ НАБОРАМ
    print(f"\n{'='*80}")
    print(f"📋 СВОДКА: Битовая плоскость k={k_plane}")
    print(f"{'='*80}")
    print(f"{'Набор':20s} | {'Макс. ёмкость':>12s} | {'Ср. ёмкость':>12s} | {'PSNR (95% ДИ)':>25s}")

    
    for ds_name in DATASETS.keys():
        if results[ds_name]['processed'] > 0:
            r = results[ds_name]
            psnr_str = f"{r['mean_psnr']:.4f} ± {r['std_psnr']:.3f} dB"
            print(f"{ds_name:20s} | {r['max_capacity']:12d} | {r['mean_capacity']:12.0f} | {psnr_str:>25s}")
    
    # 🔽 СОХРАНЕНИЕ ОТЧЁТА
    report_path = f"{OUTPUT_BASE}/research_report_k{k_plane}.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"ОТЧЁТ: Анализ битовой плоскости k={k_plane}\n")
        f.write("="*70 + "\n\n")
        
        for ds_name in DATASETS.keys():
            if results[ds_name]['processed'] > 0:
                r = results[ds_name]
                f.write(f"Набор: {ds_name}\n")
                f.write(f"  Обработано изображений: {r['processed']}\n")
                f.write(f"  Ёмкость (бит):\n")
                f.write(f"    Максимальная: {r['max_capacity']}\n")
                f.write(f"    Средняя:      {r['mean_capacity']:.0f} ± {np.std(r['capacity'], ddof=1):.0f}\n")
                f.write(f"  PSNR:\n")
                f.write(f"    Средний:      {r['mean_psnr']:.4f} ± {r['std_psnr']:.3f} dB\n")
                f.write(f"    95% ДИ:       [{r['ci_psnr'][1]:.4f}, {r['ci_psnr'][2]:.4f}] dB\n\n")
    
    print(f"\n✅ Исследование завершено!")
    print(f"📄 Отчёт сохранён: {report_path}")
    
    return results


if __name__ == "__main__":
    # === НАСТРОЙКИ (изменяйте здесь) ===
    IMAGE_PATH = "bossbase/1.bmp"      # путь к изображению из BOSSbase
    MESSAGE_PATH = "message.txt"        # наше сообщение
    OUTPUT_DIR = "results"              # папка для результатов
    K = 1                               # битовая плоскость (1 = младший бит)
    RUN_RESEARCH = True                 # 🔽 Запускать ли исследовательскую часть
    RESEARCH_K = 1                      # 🔽 Битовая плоскость для исследования
    SAMPLE_SIZE = 10                    # 🔽 Количество изображений на набор
    # ====================================

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 50)
    print("СТЕГАНОГРАФИЧЕСКИЙ АНАЛИЗАТОР")
    print("=" * 50)

    # 🔽 Запуск исследовательской части
    if RUN_RESEARCH:
        run_research_part(k_plane=RESEARCH_K, sample_size=SAMPLE_SIZE)
        print("\n" + "="*50)

    # 1. Извлечение всех 8 битовых плоскостей
    print("\n1. Извлечение битовых плоскостей...")
    for k in range(1, 9):
        extract_bitplane(IMAGE_PATH, k, f"{OUTPUT_DIR}/bitplane_{k}.bmp")

    # 2. Внедрение сообщения
    print("\n2. Внедрение сообщения...")
    stego_path = f"{OUTPUT_DIR}/stego_k{K}.bmp"
    embed_message(IMAGE_PATH, K, MESSAGE_PATH, stego_path)

    # 3. Расчёт метрик
    calculate_metrics(IMAGE_PATH, stego_path)

    # 4. Извлечение сообщения (проверка)
    print("\n3. Извлечение сообщения для проверки...")
    recovered_path = f"{OUTPUT_DIR}/recovered.txt"
    extract_message(stego_path, K, recovered_path)

    # Проверка целостности
    with open(MESSAGE_PATH, 'rb') as f1, open(recovered_path, 'rb') as f2:
        orig_data = f1.read()
        rec_data = f2.read()
        if orig_data[:len(rec_data)] == rec_data:
            print("✓ Сообщение восстановлено БЕЗ ОШИБОК!")
        else:
            print("⚠ Ошибки при восстановлении!")

    print("\n🎯 Готово! Результаты в папке:", OUTPUT_DIR)