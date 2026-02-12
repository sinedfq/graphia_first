import cv2
import numpy as np
import os
import sys
from pathlib import Path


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
    from skimage.metrics import structural_similarity as ssim
    import math

    orig = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
    stego = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE)

    mse = np.mean((orig.astype(float) - stego.astype(float)) ** 2)
    psnr = 20 * math.log10(255 / math.sqrt(mse)) if mse else float('inf')
    ssim_val = ssim(orig, stego, data_range=255)

    print(f"\nМетрики качества:")
    print(f"  PSNR: {psnr:.2f} dB")
    print(f"  MSE:  {mse:.2f}")
    print(f"  SSIM: {ssim_val:.4f}")
    return psnr, mse, ssim_val


if __name__ == "__main__":
    # === НАСТРОЙКИ (изменяйте здесь) ===
    IMAGE_PATH = "bossbase/1.bmp"  # путь к изображению из BOSSbase
    MESSAGE_PATH = "message.txt"  # наше сообщение
    OUTPUT_DIR = "results"  # папка для результатов
    K = 1  # битовая плоскость (1 = младший бит)
    # ====================================

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 50)
    print("СТЕГАНОГРАФИЧЕСКИЙ АНАЛИЗАТОР")
    print("=" * 50)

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

    print("\nГотово! Результаты в папке:", OUTPUT_DIR)