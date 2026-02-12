# convert_medical.py
import cv2
import os
from pathlib import Path

input_dir = "bossbase_med"  # папка с исходными снимками
output_dir = "medical_bmp"
os.makedirs(output_dir, exist_ok=True)

count = 0
for fname in os.listdir(input_dir):
    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
        img = cv2.imread(f"{input_dir}/{fname}", cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (512, 512))
            cv2.imwrite(f"{output_dir}/{count:03d}.bmp", img)
            count += 1
            if count >= 100:
                break
print(f"✅ Конвертировано {count} медицинских снимков")