import cv2
import os
import glob

input_dir = "text/"  # Папка с JPG-изображениями
output_dir = "bossbase_texture"
os.makedirs(output_dir, exist_ok=True)

# Получаем все JPG/JPEG файлы из одной папки
image_paths = glob.glob(os.path.join(input_dir, "*.jpg")) + \
              glob.glob(os.path.join(input_dir, "*.jpeg")) + \
              glob.glob(os.path.join(input_dir, "*.JPG")) + \
              glob.glob(os.path.join(input_dir, "*.JPEG"))

count = 0
for img_path in image_paths[:100]:  # Берём максимум 100 изображений
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(f"{output_dir}/{count:03d}.bmp", img)
        count += 1

print(f"✅ Конвертировано {count} изображений")