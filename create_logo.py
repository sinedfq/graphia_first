import numpy as np
import cv2

# Создаём простой логотип (белый текст на чёрном фоне)
watermark = np.zeros((100, 200), dtype=np.uint8)
cv2.putText(watermark, "WATERMARK", (20, 60), 
            cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 2)
cv2.imwrite("test_watermark.bmp", watermark)
print("✓ Тестовый водяной знак создан: test_watermark.bmp")