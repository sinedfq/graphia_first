import cv2
import numpy as np
import os
import math
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from scipy import stats
import hashlib

# ===== КОНФИГУРАЦИЯ =====
DATASETS = {
    "Естественные": "bossbase",
    "Медицинские": "medical_bmp",
    "Иные": "bossbase_texture"
}

OUTPUT_BASE = "watermark_results"
os.makedirs(OUTPUT_BASE, exist_ok=True)

class DigitalWatermark:
    """Класс для работы с цифровыми водяными знаками"""
    
    def __init__(self):
        self.secret_key = None
        self.adaptive_variant = 1  # 1 - градиент, 2 - дисперсия, 3 - контраст
        
    def set_secret_key(self, key):
        """Установка секретного ключа для генерации порядка внедрения"""
        self.secret_key = key
        
    def generate_embedding_order(self, width, height, channels=1):
        """Генерация псевдослучайного порядка внедрения на основе ключа"""
        if self.secret_key is None:
            self.secret_key = "default_key"
            
        # Используем хеш ключа для генерации последовательности
        seed = int(hashlib.sha256(self.secret_key.encode()).hexdigest(), 16) % (2**32)
        np.random.seed(seed)
        
        total_pixels = width * height * channels
        indices = np.arange(total_pixels)
        np.random.shuffle(indices)
        return indices
    
    def calculate_local_gradient(self, img, block_size=8):
        """Расчет локального градиента для адаптивного внедрения (вариант 1)"""
        h, w = img.shape
        gradient_map = np.zeros((h, w), dtype=np.float32)
        
        # Вычисляем градиенты по x и y
        grad_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        
        # Магнитуда градиента
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Усредняем по блокам
        for i in range(0, h - block_size + 1, block_size):
            for j in range(0, w - block_size + 1, block_size):
                block = magnitude[i:i+block_size, j:j+block_size]
                gradient_map[i:i+block_size, j:j+block_size] = np.mean(block)
                
        return gradient_map
    
    def calculate_local_variance(self, img, block_size=8):
        """Расчет локальной дисперсии для адаптивного внедрения (вариант 2)"""
        h, w = img.shape
        variance_map = np.zeros((h, w), dtype=np.float32)
        
        img_float = img.astype(np.float32)
        
        for i in range(0, h - block_size + 1, block_size):
            for j in range(0, w - block_size + 1, block_size):
                block = img_float[i:i+block_size, j:j+block_size]
                variance = np.var(block)
                variance_map[i:i+block_size, j:j+block_size] = variance
                
        return variance_map
    
    def calculate_local_contrast(self, img, block_size=8):
        """Расчет локального контраста для адаптивного внедрения (вариант 3)"""
        h, w = img.shape
        contrast_map = np.zeros((h, w), dtype=np.float32)
        
        for i in range(0, h - block_size + 1, block_size):
            for j in range(0, w - block_size + 1, block_size):
                block = img[i:i+block_size, j:j+block_size]
                contrast = (np.max(block) - np.min(block)) / (np.max(block) + np.min(block) + 1e-10)
                contrast_map[i:i+block_size, j:j+block_size] = contrast
                
        return contrast_map
    
    def prepare_watermark_bits(self, watermark_img):
        """Подготовка битов водяного знака из изображения-логотипа"""
        if len(watermark_img.shape) == 3:
            watermark_gray = cv2.cvtColor(watermark_img, cv2.COLOR_BGR2GRAY)
        else:
            watermark_gray = watermark_img
            
        # Бинаризация водяного знака
        _, watermark_binary = cv2.threshold(watermark_gray, 128, 255, cv2.THRESH_BINARY)
        watermark_binary = (watermark_binary > 127).astype(np.uint8)
        
        bits = watermark_binary.flatten()
        return bits
    
    def embed_lsb(self, container_img, watermark_bits, secret_key=None, max_fill_ratio=0.5):
        """
        LSB внедрение водяного знака
        max_fill_ratio: доля ёмкости для внедрения (0.0–1.0)
        """
        if secret_key:
            self.set_secret_key(secret_key)
            
        if len(container_img.shape) == 3:
            container = cv2.cvtColor(container_img, cv2.COLOR_BGR2GRAY)
        else:
            container = container_img.copy()
            
        h, w = container.shape
        indices = self.generate_embedding_order(w, h)
        
        flat_container = container.flatten().copy()
        watermark_bits = np.array(watermark_bits, dtype=np.uint8)
        
        # 🔧 ИСПРАВЛЕНО: используем max_fill_ratio вместо жёсткого 50%
        max_bits = int(len(flat_container) * max_fill_ratio)
        bits_to_embed = min(len(watermark_bits), max_bits)
        
        for i in range(bits_to_embed):
            pos = indices[i]
            flat_container[pos] = (flat_container[pos] & 0xFE) | watermark_bits[i]
            
        stego_img = flat_container.reshape(h, w)
        return stego_img, bits_to_embed

    def embed_adaptive(self, container_img, watermark_bits, variant=1, block_size=32, max_fill_ratio=0.5):
        """
        Адаптивное внедрение водяного знака
        max_fill_ratio: доля ёмкости для внедрения (0.0–1.0)
        """
        if len(container_img.shape) == 3:
            container = cv2.cvtColor(container_img, cv2.COLOR_BGR2GRAY)
        else:
            container = container_img.copy()
            
        h, w = container.shape
        
        # Расчёт карты приоритета
        if variant == 1:
            gx = cv2.Sobel(container, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(container, cv2.CV_32F, 0, 1, ksize=3)
            priority = np.sqrt(gx**2 + gy**2)
        elif variant == 2:
            priority = np.zeros((h, w), dtype=np.float32)
            for i in range(0, h - block_size + 1, block_size):
                for j in range(0, w - block_size + 1, block_size):
                    block = container[i:i+block_size, j:j+block_size].astype(np.float32)
                    priority[i:i+block_size, j:j+block_size] = np.var(block)
        else:
            priority = np.zeros((h, w), dtype=np.float32)
            for i in range(0, h - block_size + 1, block_size):
                for j in range(0, w - block_size + 1, block_size):
                    block = container[i:i+block_size, j:j+block_size]
                    mx, mn = block.max(), block.min()
                    priority[i:i+block_size, j:j+block_size] = (mx - mn) / (mx + mn + 1e-10)
        
        # Порядок внедрения
        flat_priority = priority.flatten()
        all_indices = self.generate_embedding_order(w, h)  # или checkerboard
        sorted_indices = sorted(all_indices, key=lambda x: flat_priority[x], reverse=True)
        
        flat_container = container.flatten().copy()
        watermark_bits = np.array(watermark_bits, dtype=np.uint8)
        
        # 🔧 ИСПРАВЛЕНО: используем max_fill_ratio
        max_bits = int(len(flat_container) * max_fill_ratio)
        bits_to_embed = min(len(watermark_bits), max_bits)
        
        for i in range(bits_to_embed):
            pos = sorted_indices[i]
            flat_container[pos] = (flat_container[pos] & 0xFE) | watermark_bits[i]
        
        stego_img = flat_container.reshape(h, w)
        return stego_img, bits_to_embed, priority

    def extract_lsb(self, stego_img, num_bits, secret_key=None):
        """Извлечение водяного знака из LSB"""
        if secret_key:
            self.set_secret_key(secret_key)
            
        if len(stego_img.shape) == 3:
            stego = cv2.cvtColor(stego_img, cv2.COLOR_BGR2GRAY)
        else:
            stego = stego_img.copy()
            
        h, w = stego.shape
        indices = self.generate_embedding_order(w, h)
        
        flat_stego = stego.flatten()
        extracted_bits = np.zeros(num_bits, dtype=np.uint8)
        
        for i in range(num_bits):
            pos = indices[i]
            extracted_bits[i] = flat_stego[pos] & 1
            
        return extracted_bits
    
    
    def extract_adaptive(self, stego_img, num_bits, variant=1, block_size=8):
        """Извлечение водяного знака при адаптивном внедрении"""
        if len(stego_img.shape) == 3:
            stego = cv2.cvtColor(stego_img, cv2.COLOR_BGR2GRAY)
        else:
            stego = stego_img.copy()
            
        h, w = stego.shape
        
        # Повторяем расчет карты адаптации
        if variant == 1:
            adaptation_map = self.calculate_local_gradient(stego, block_size)
        elif variant == 2:
            adaptation_map = self.calculate_local_variance(stego, block_size)
        elif variant == 3:
            adaptation_map = self.calculate_local_contrast(stego, block_size)
        
        adaptation_map = adaptation_map / (np.max(adaptation_map) + 1e-10)
        flat_adaptation = adaptation_map.flatten()
        indices = np.argsort(flat_adaptation)[::-1]
        
        flat_stego = stego.flatten()
        extracted_bits = np.zeros(num_bits, dtype=np.uint8)
        
        for i in range(num_bits):
            pos = indices[i]
            extracted_bits[i] = flat_stego[pos] & 1
            
        return extracted_bits
    
    def verify_watermark(self, original_bits, extracted_bits):
        """
        Проверка корректности извлечения водяного знака
        Возвращает: similarity_percentage, bit_error_rate
        """
        min_len = min(len(original_bits), len(extracted_bits))
        if min_len == 0:
            return 0.0, 1.0
            
        matching_bits = np.sum(original_bits[:min_len] == extracted_bits[:min_len])
        similarity = (matching_bits / min_len) * 100
        ber = 1 - (matching_bits / min_len)
        
        return similarity, ber
    
    def calculate_psnr(self, original, stego):
        """Расчет PSNR"""
        mse = np.mean((original.astype(float) - stego.astype(float)) ** 2)
        if mse == 0:
            return float('inf')
        psnr = 20 * math.log10(255 / math.sqrt(mse))
        return psnr


def calculate_confidence_interval(psnr_values, alpha=0.05):
    """
    Расчет доверительного интервала для среднего значения PSNR
    Возвращает: mean, lower_bound, upper_bound
    """
    n = len(psnr_values)
    mean = np.mean(psnr_values)
    std = np.std(psnr_values, ddof=1)  # ddof=1 для несмещенной оценки
    
    # Используем t-распределение Стьюдента
    t_value = stats.t.ppf(1 - alpha/2, n - 1)
    margin_of_error = t_value * (std / math.sqrt(n))
    
    return mean, mean - margin_of_error, mean + margin_of_error


class WatermarkApp:
    """Графический интерфейс приложения"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Цифровые водяные знаки")
        self.root.geometry("900x700")
        
        self.watermark = DigitalWatermark()
        self.container_img = None
        self.watermark_img = None
        self.stego_img = None
        self.extracted_bits = None
        self.original_bits = None
        self.embedded_bits_count = 0
        
        self.create_widgets()
        
    def create_widgets(self):
        # Фрейм для загрузки изображений
        load_frame = tk.LabelFrame(self.root, text="Загрузка изображений", padx=10, pady=10)
        load_frame.pack(fill="x", padx=10, pady=5)
        
        tk.Button(load_frame, text="Загрузить контейнер", command=self.load_container).pack(side="left", padx=5)
        self.container_label = tk.Label(load_frame, text="Контейнер: не выбран")
        self.container_label.pack(side="left", padx=10)
        
        tk.Button(load_frame, text="Загрузить водяной знак (логотип)", command=self.load_watermark).pack(side="left", padx=5)
        self.watermark_label = tk.Label(load_frame, text="Водяной знак: не выбран")
        self.watermark_label.pack(side="left", padx=10)
        
        # Фрейм для выбора метода
        method_frame = tk.LabelFrame(self.root, text="Метод внедрения", padx=10, pady=10)
        method_frame.pack(fill="x", padx=10, pady=5)
        
        self.method_var = tk.StringVar(value="lsb")
        tk.Radiobutton(method_frame, text="LSB внедрение", variable=self.method_var, value="lsb").pack(side="left", padx=10)
        tk.Radiobutton(method_frame, text="Адаптивное внедрение", variable=self.method_var, value="adaptive").pack(side="left", padx=10)
        
        # Фрейм для параметров адаптивного метода
        self.adaptive_frame = tk.LabelFrame(self.root, text="Параметры адаптивного внедрения", padx=10, pady=10)
        
        self.adaptive_variant_var = tk.IntVar(value=1)
        tk.Radiobutton(self.adaptive_frame, text="По локальному градиенту (вариант 1)", 
                      variable=self.adaptive_variant_var, value=1).pack(anchor="w")
        tk.Radiobutton(self.adaptive_frame, text="По локальной дисперсии (вариант 2)", 
                      variable=self.adaptive_variant_var, value=2).pack(anchor="w")
        tk.Radiobutton(self.adaptive_frame, text="По локальному контрасту (вариант 3)", 
                      variable=self.adaptive_variant_var, value=3).pack(anchor="w")
        
        tk.Label(self.adaptive_frame, text="Размер блока:").pack(side="left", padx=5)
        self.block_size_var = tk.StringVar(value="8")
        tk.Entry(self.adaptive_frame, textvariable=self.block_size_var, width=5).pack(side="left", padx=5)
        
        # Фрейм для секретного ключа
        key_frame = tk.LabelFrame(self.root, text="Секретный ключ", padx=10, pady=10)
        key_frame.pack(fill="x", padx=10, pady=5)
        
        self.key_var = tk.StringVar(value="my_secret_key_2026")
        tk.Entry(key_frame, textvariable=self.key_var, width=40).pack(side="left", padx=5)
        tk.Label(key_frame, text="(для LSB метода)").pack(side="left", padx=5)
        
        # Кнопки управления
        btn_frame = tk.Frame(self.root, pady=10)
        btn_frame.pack()
        
        tk.Button(btn_frame, text="Внедрить водяной знак", command=self.embed_watermark, 
                 bg="lightgreen", padx=20, pady=5).pack(side="left", padx=10)
        tk.Button(btn_frame, text="Извлечь водяной знак", command=self.extract_watermark, 
                 bg="lightblue", padx=20, pady=5).pack(side="left", padx=10)
        tk.Button(btn_frame, text="Сохранить результаты", command=self.save_results, 
                 bg="lightyellow", padx=20, pady=5).pack(side="left", padx=10)
        
        # Фрейм для результатов
        result_frame = tk.LabelFrame(self.root, text="Результаты", padx=10, pady=10)
        result_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        self.result_text = tk.Text(result_frame, height=15, width=100)
        self.result_text.pack(fill="both", expand=True)
        
        scrollbar = tk.Scrollbar(self.result_text, command=self.result_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.result_text.config(yscrollcommand=scrollbar.set)
        
        self.adaptive_frame.pack(fill="x", padx=10, pady=5)
        
    def load_container(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg")])
        if file_path:
            self.container_img = cv2.imread(file_path)
            self.container_label.config(text=f"Контейнер: {os.path.basename(file_path)}")
            self.log(f"✓ Загружен контейнер: {file_path}")
            
    def load_watermark(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg")])
        if file_path:
            self.watermark_img = cv2.imread(file_path)
            self.watermark_label.config(text=f"Водяной знак: {os.path.basename(file_path)}")
            self.log(f"✓ Загружен водяной знак: {file_path}")
            
    def log(self, message):
        self.result_text.insert(tk.END, message + "\n")
        self.result_text.see(tk.END)
        
    def embed_watermark(self):
        if self.container_img is None or self.watermark_img is None:
            messagebox.showerror("Ошибка", "Загрузите контейнер и водяной знак!")
            return
            
        method = self.method_var.get()
        secret_key = self.key_var.get()
        
        try:
            # Подготовка битов водяного знака
            self.original_bits = self.watermark.prepare_watermark_bits(self.watermark_img)
            self.log(f"\n{'='*60}")
            self.log(f"Внедрение водяного знака")
            self.log(f"{'='*60}")
            self.log(f"Количество бит водяного знака: {len(self.original_bits)}")
            
            if method == "lsb":
                self.log(f"\nМетод: LSB внедрение")
                self.log(f"Секретный ключ: {secret_key}")
                
                self.stego_img, self.embedded_bits_count = self.watermark.embed_lsb(
                    self.container_img, self.original_bits, secret_key
                )
                
            else:  # adaptive
                variant = self.adaptive_variant_var.get()
                block_size = int(self.block_size_var.get())
                
                self.log(f"\nМетод: Адаптивное внедрение")
                self.log(f"Вариант: {variant}")
                self.log(f"Размер блока: {block_size}")
                
                self.stego_img, self.embedded_bits_count, adaptation_map = self.watermark.embed_adaptive(
                    self.container_img, self.original_bits, variant, block_size
                )
                
                # # Сохранение карты адаптации
                # plt.figure(figsize=(8, 6))
                # plt.imshow(adaptation_map, cmap='hot')
                # plt.colorbar(label='Значение адаптации')
        
            
                plt.close()
   
                
            # Расчет метрик
            if len(self.container_img.shape) == 3:
                container_gray = cv2.cvtColor(self.container_img, cv2.COLOR_BGR2GRAY)
            else:
                container_gray = self.container_img
                
            psnr = self.watermark.calculate_psnr(container_gray, self.stego_img)
            capacity = self.container_img.shape[0] * self.container_img.shape[1]
            if len(self.container_img.shape) == 3:
                capacity *= self.container_img.shape[2]
                
            utilization = (self.embedded_bits_count / (capacity // 2)) * 100
            
            self.log(f"\n{'='*60}")
            self.log(f"Результаты внедрения:")
            self.log(f"{'='*60}")
            self.log(f"Внедрено бит: {self.embedded_bits_count}")
            self.log(f"Емкость контейнера: {capacity} бит")
            self.log(f"Использование емкости: {utilization:.2f}%")
            self.log(f"PSNR: {psnr:.2f} dB")
            self.log(f"{'='*60}\n")
            
            messagebox.showinfo("Успех", f"Водяной знак внедрен!\nPSNR: {psnr:.2f} dB")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при внедрении: {str(e)}")
            self.log(f"✗ Ошибка: {str(e)}")
            
    def extract_watermark(self):
        if self.stego_img is None or self.original_bits is None:
            messagebox.showerror("Ошибка", "Сначала внедрите водяной знак!")
            return
            
        method = self.method_var.get()
        secret_key = self.key_var.get()
        
        try:
            self.log(f"\n{'='*60}")
            self.log(f"Извлечение водяного знака")
            self.log(f"{'='*60}")
            
            if method == "lsb":
                self.extracted_bits = self.watermark.extract_lsb(
                    self.stego_img, self.embedded_bits_count, secret_key
                )
            else:
                variant = self.adaptive_variant_var.get()
                block_size = int(self.block_size_var.get())
                
                self.extracted_bits = self.watermark.extract_adaptive(
                    self.stego_img, self.embedded_bits_count, variant, block_size
                )
                
            # Проверка водяного знака
            similarity, ber = self.watermark.verify_watermark(self.original_bits, self.extracted_bits)
            
            self.log(f"Извлечено бит: {len(self.extracted_bits)}")
            self.log(f"Сходство с оригиналом: {similarity:.2f}%")
            self.log(f"Bit Error Rate (BER): {ber:.4f}")
            self.log(f"{'='*60}\n")
            
            if similarity > 95:
                messagebox.showinfo("Успех", f"Водяной знак извлечен!\nСходство: {similarity:.2f}%")
            else:
                messagebox.showwarning("Внимание", f"Водяной знак извлечен с ошибками.\nСходство: {similarity:.2f}%")
                
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при извлечении: {str(e)}")
            self.log(f"✗ Ошибка: {str(e)}")
            
    def save_results(self):
        if self.stego_img is None:
            messagebox.showerror("Ошибка", "Нет результатов для сохранения!")
            return
            
        # Сохранение стего-изображения
        stego_path = f"{OUTPUT_BASE}/stego_image.bmp"
        cv2.imwrite(stego_path, self.stego_img)
        self.log(f"✓ Стего-изображение сохранено: {stego_path}")
        
        # Сохранение извлеченного водяного знака
        if self.extracted_bits is not None:
            h, w = self.watermark_img.shape[:2]
            extracted_watermark = self.extracted_bits[:h*w].reshape(h, w) * 255
            extracted_watermark = extracted_watermark.astype(np.uint8)
            
            extracted_path = f"{OUTPUT_BASE}/extracted_watermark.bmp"
            cv2.imwrite(extracted_path, extracted_watermark)
            self.log(f"✓ Извлеченный водяной знак сохранен: {extracted_path}")
            
        messagebox.showinfo("Успех", f"Результаты сохранены в папку: {OUTPUT_BASE}")

def run_research_part():
    """
    Исследовательская часть: сравнение LSB и адаптивного метода
    при 50% и 100% заполнении контейнера
    """
    print("\n" + "="*80)
    print("ИССЛЕДОВАТЕЛЬСКАЯ ЧАСТЬ: PSNR при разной степени заполнения")
    print("="*80)
    
    # Создаём папку для графиков
    plots_dir = f"{OUTPUT_BASE}/plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    watermark = DigitalWatermark()
    results = {}
    
    # ===== ДИАГНОСТИКА ПЕРЕД ЗАПУСКОМ =====
    print(f"\n🔍 ДИАГНОСТИКА:")
    test_folder = list(DATASETS.values())[0]
    if os.path.exists(test_folder):
        test_files = [f for f in os.listdir(test_folder) if f.endswith('.bmp')]
        if test_files:
            test_img = cv2.imread(os.path.join(test_folder, test_files[0]))
            if test_img is not None:
                h, w = test_img.shape[:2]
                print(f"   Размер изображения: {w}×{h} = {w*h} пикселей")
                print(f"   50% ёмкости: {w*h//2} бит")
                print(f"   100% ёмкости: {w*h} бит")
                
                # Проверка методов
                test_bits_50 = np.random.randint(0, 2, w*h//2).astype(np.uint8)
                test_bits_100 = np.random.randint(0, 2, w*h).astype(np.uint8)
                
                _, n50 = watermark.embed_lsb(test_img, test_bits_50, secret_key="test", max_fill_ratio=0.5)
                _, n100 = watermark.embed_lsb(test_img, test_bits_100, secret_key="test", max_fill_ratio=1.0)
                
                print(f"   LSB 50%: внедрено {n50} бит")
                print(f"   LSB 100%: внедрено {n100} бит")
                
                if n50 == n100:
                    print(f"   ⚠️  ВНИМАНИЕ: Проверьте параметр max_fill_ratio в методах!")
                else:
                    print(f"   ✅ Методы корректно обрабатывают разный объём данных")
    else:
        print(f"   ⚠️  Папка {test_folder} не найдена")
    
    # Тестовые водяные знаки (будут сгенерированы для каждого изображения)
    
    # ===== СБОР ДАННЫХ =====
    for dataset_name, folder in DATASETS.items():
        print(f"\n📁 Обработка набора: {dataset_name}")
        print("-" * 60)
        
        if not os.path.exists(folder):
            print(f"  ✗ Папка {folder} не найдена!")
            continue
        
        image_files = [f for f in os.listdir(folder) if f.endswith(('.bmp', '.png'))][:10]
        if not image_files:
            print(f"  ✗ Изображения не найдены!")
            continue
        
        # Инициализация результатов для набора
        results[dataset_name] = {
            'lsb_50': [], 'lsb_100': [],
            'adapt_50': [], 'adapt_100': [],
            'capacity_lsb_50': [], 'capacity_lsb_100': [],  # 🔽 ДОБАВЛЕНО
            'capacity_adapt_50': [], 'capacity_adapt_100': []  # 🔽 ДОБАВЛЕНО
        }
        
        sample_images = []
        
        for idx, fname in enumerate(image_files, 1):
            img_path = os.path.join(folder, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            try:
                if len(img.shape) == 3:
                    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                else:
                    img_gray = img.copy()
                
                h, w = img_gray.shape
                full_capacity = h * w  # 100% ёмкости
                
                # ===== Генерируем РАЗНЫЕ водяные знаки для 50% и 100% =====
                wm_50 = np.random.randint(0, 2, full_capacity//2).astype(np.uint8)
                wm_100 = np.random.randint(0, 2, full_capacity).astype(np.uint8)
                
                # ===== LSB: 50% заполнения =====
                stego_lsb_50, n_lsb_50 = watermark.embed_lsb(
                    img.copy(), wm_50, secret_key="research", max_fill_ratio=0.5
                )
                psnr_lsb_50 = watermark.calculate_psnr(img_gray, stego_lsb_50)
                results[dataset_name]['lsb_50'].append(psnr_lsb_50)
                results[dataset_name]['capacity_lsb_50'].append(n_lsb_50)  # 🔽 ДОБАВЛЕНО

                # ===== LSB: 100% заполнения =====
                stego_lsb_100, n_lsb_100 = watermark.embed_lsb(
                    img.copy(), wm_100, secret_key="research", max_fill_ratio=1.0
                )
                psnr_lsb_100 = watermark.calculate_psnr(img_gray, stego_lsb_100)
                results[dataset_name]['lsb_100'].append(psnr_lsb_100)
                results[dataset_name]['capacity_lsb_100'].append(n_lsb_100)  # 🔽 ДОБАВЛЕНО

                # ===== Адаптивный: 50% заполнения =====
                stego_adapt_50, n_adapt_50, adapt_map = watermark.embed_adaptive(
                    img.copy(), wm_50, variant=1, block_size=32, max_fill_ratio=0.5
                )
                psnr_adapt_50 = watermark.calculate_psnr(img_gray, stego_adapt_50)
                results[dataset_name]['adapt_50'].append(psnr_adapt_50)
                results[dataset_name]['capacity_adapt_50'].append(n_adapt_50)  # 🔽 ДОБАВЛЕНО

                # ===== Адаптивный: 100% заполнения =====
                stego_adapt_100, n_adapt_100, _ = watermark.embed_adaptive(
                    img.copy(), wm_100, variant=1, block_size=32, max_fill_ratio=1.0
                )
                psnr_adapt_100 = watermark.calculate_psnr(img_gray, stego_adapt_100)
                results[dataset_name]['adapt_100'].append(psnr_adapt_100)
                results[dataset_name]['capacity_adapt_100'].append(n_adapt_100)  # 🔽 ДОБАВЛЕНО
                # Сохраняем примеры для первого изображения
                if idx == 1:
                    sample_images.append({
                        'name': fname,
                        'original': img_gray.copy(),
                        'lsb_50': stego_lsb_50.copy(), 'psnr_lsb_50': psnr_lsb_50, 'n_lsb_50': n_lsb_50,
                        'lsb_100': stego_lsb_100.copy(), 'psnr_lsb_100': psnr_lsb_100, 'n_lsb_100': n_lsb_100,
                        'adapt_50': stego_adapt_50.copy(), 'psnr_adapt_50': psnr_adapt_50, 'n_adapt_50': n_adapt_50,
                        'adapt_100': stego_adapt_100.copy(), 'psnr_adapt_100': psnr_adapt_100, 'n_adapt_100': n_adapt_100,
                        'adapt_map': adapt_map.copy()
                    })
                
                print(f"  [{idx}] {fname}:")
                print(f"       Ёмкость: {full_capacity} пикселей")
                print(f"       LSB: 50%={n_lsb_50} бит, PSNR={psnr_lsb_50:.2f} dB | 100%={n_lsb_100} бит, PSNR={psnr_lsb_100:.2f} dB")
                print(f"       Adapt: 50%={n_adapt_50} бит, PSNR={psnr_adapt_50:.2f} dB | 100%={n_adapt_100} бит, PSNR={psnr_adapt_100:.2f} dB")
                
                # Проверка на одинаковость
                if abs(psnr_lsb_50 - psnr_lsb_100) < 0.01:
                    print(f"       ⚠️  LSB: PSNR одинаковый!")
                if abs(psnr_adapt_50 - psnr_adapt_100) < 0.01:
                    print(f"       ⚠️  Adapt: PSNR одинаковый!")
                
            except Exception as e:
                print(f"  ✗ Ошибка {fname}: {e}")
                import traceback
                traceback.print_exc()
                continue
        # Статистика по набору
        for key in ['lsb_50', 'lsb_100', 'adapt_50', 'adapt_100']:
            if results[dataset_name][key]:
                mean = np.mean(results[dataset_name][key])
                std = np.std(results[dataset_name][key], ddof=1)
                print(f"  📊 {key}: средний PSNR = {mean:.2f} ± {std:.2f} dB")

        print(f"  💾 Ёмкость внедрения:")
        for label, cap_key in [('LSB 50%', 'capacity_lsb_50'), ('LSB 100%', 'capacity_lsb_100'),
                            ('Adapt 50%', 'capacity_adapt_50'), ('Adapt 100%', 'capacity_adapt_100')]:
            caps = results[dataset_name].get(cap_key, [])
            if caps:
                max_cap = max(caps)
                mean_cap = np.mean(caps)
                print(f"     {label:12s} | макс: {max_cap:8.0f} бит | ср: {mean_cap:8.0f} бит")
    
    # 🔧 Проверка данных
    valid_datasets = [ds for ds in DATASETS.keys() if results.get(ds) and results[ds]['lsb_50']]
    if not valid_datasets:
        print(f"\n⚠️  Нет данных для графиков!")
        print(f"Проверьте пути к папкам:")
        for name, path in DATASETS.items():
            exists = "✓" if os.path.exists(path) else "✗"
            print(f"  {exists} {name}: {path}")
        return results
    
    # ===== ГЕНЕРАЦИЯ ГРАФИКОВ =====
    print(f"\n📊 Генерация графиков...")
    
    # 1. Сравнение методов при 50% и 100% заполнения
    plt.figure(figsize=(12, 7))
    x = np.arange(len(valid_datasets))
    width = 0.2
    
    data = {
        'LSB 50%': [np.mean(results[ds]['lsb_50']) for ds in valid_datasets],
        'LSB 100%': [np.mean(results[ds]['lsb_100']) for ds in valid_datasets],
        'Adapt 50%': [np.mean(results[ds]['adapt_50']) for ds in valid_datasets],
        'Adapt 100%': [np.mean(results[ds]['adapt_100']) for ds in valid_datasets],
    }
    colors = ['skyblue', 'steelblue', 'lightcoral', 'darkred']
    
    for i, (label, values) in enumerate(data.items()):
        plt.bar(x + i*width - 1.5*width, values, width, label=label, 
                color=colors[i], edgecolor='black', alpha=0.9)
    
    plt.xlabel('Тип изображений', fontsize=11)
    plt.ylabel('PSNR (dB)', fontsize=11)
    plt.title('Сравнение PSNR: LSB vs Адаптивный при 50% и 100% заполнения', 
              fontsize=13, fontweight='bold')
    plt.xticks(x, valid_datasets, rotation=15)
    plt.legend(fontsize=9)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.axhline(y=40, color='green', linestyle=':', alpha=0.4, label='Порог 40 dB')
    plt.axhline(y=30, color='orange', linestyle=':', alpha=0.4, label='Порог 30 dB')
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/psnr_fill_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Сохранён: psnr_fill_comparison.png")
    
    # 2. Падение PSNR при переходе от 50% к 100%
    plt.figure(figsize=(10, 6))
    drop_lsb = [np.mean(results[ds]['lsb_50']) - np.mean(results[ds]['lsb_100']) for ds in valid_datasets]
    drop_adapt = [np.mean(results[ds]['adapt_50']) - np.mean(results[ds]['adapt_100']) for ds in valid_datasets]
    
    x_pos = np.arange(len(valid_datasets))
    plt.bar(x_pos - 0.2, drop_lsb, 0.4, label='LSB', color='skyblue', edgecolor='navy')
    plt.bar(x_pos + 0.2, drop_adapt, 0.4, label='Адаптивный', color='lightcoral', edgecolor='darkred')
    
    plt.xlabel('Тип изображений', fontsize=11)
    plt.ylabel('Падение PSNR (dB)', fontsize=11)
    plt.title('Деградация качества при увеличении заполнения с 50% до 100%', 
              fontsize=12, fontweight='bold')
    plt.xticks(x_pos, valid_datasets, rotation=15)
    plt.legend()
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/psnr_drop.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Сохранён: psnr_drop.png")
    
    # 3. Доверительные интервалы для 100% заполнения
    plt.figure(figsize=(10, 6))
    ci_lsb = [calculate_confidence_interval(results[ds]['lsb_100']) for ds in valid_datasets]
    ci_adapt = [calculate_confidence_interval(results[ds]['adapt_100']) for ds in valid_datasets]
    
    y_pos = np.arange(len(valid_datasets))
    
    # LSB
    means_lsb = [c[0] for c in ci_lsb]
    errors_lsb = [(c[0]-c[1], c[2]-c[0]) for c in ci_lsb]
    plt.errorbar(y_pos - 0.15, means_lsb, yerr=np.array(errors_lsb).T, fmt='s', 
                 capsize=5, color='blue', ecolor='lightblue', label='LSB 100%', markersize=6)
    
    # Adaptive
    means_adapt = [c[0] for c in ci_adapt]
    errors_adapt = [(c[0]-c[1], c[2]-c[0]) for c in ci_adapt]
    plt.errorbar(y_pos + 0.15, means_adapt, yerr=np.array(errors_adapt).T, fmt='^', 
                 capsize=5, color='red', ecolor='lightcoral', label='Adaptive 100%', markersize=6)
    
    plt.xlabel('Набор изображений', fontsize=11)
    plt.ylabel('PSNR (dB)', fontsize=11)
    plt.title('95% доверительные интервалы PSNR при 100% заполнении', 
              fontsize=12, fontweight='bold')
    plt.xticks(y_pos, valid_datasets, rotation=15)
    plt.legend(fontsize=9)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(f"{plots_dir}/ci_100percent.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Сохранён: ci_100percent.png")
    
    # 4. Примеры изображений при разном заполнении
    for sample in sample_images:
        fig, axes = plt.subplots(2, 4, figsize=(18, 10))
        fig.suptitle(f"Пример заполнения: {sample['name']}", fontsize=14, fontweight='bold')
        
        # Оригинальное
        axes[0, 0].imshow(sample['original'], cmap='gray')
        axes[0, 0].set_title('Оригинал', fontsize=9)
        axes[0, 0].axis('off')
        
        # LSB 50%
        axes[0, 1].imshow(sample['lsb_50'], cmap='gray')
        axes[0, 1].set_title(f'LSB 50%\n{sample["n_lsb_50"]} бит\nPSNR: {sample["psnr_lsb_50"]:.1f} dB', fontsize=9)
        axes[0, 1].axis('off')
        
        # LSB 100%
        axes[0, 2].imshow(sample['lsb_100'], cmap='gray')
        axes[0, 2].set_title(f'LSB 100%\n{sample["n_lsb_100"]} бит\nPSNR: {sample["psnr_lsb_100"]:.1f} dB', fontsize=9)
        axes[0, 2].axis('off')
        
        # Адаптивный 50%
        axes[0, 3].imshow(sample['adapt_50'], cmap='gray')
        axes[0, 3].set_title(f'Adapt 50%\n{sample["n_adapt_50"]} бит\nPSNR: {sample["psnr_adapt_50"]:.1f} dB', fontsize=9)
        axes[0, 3].axis('off')
        
        # Адаптивный 100%
        axes[1, 0].imshow(sample['adapt_100'], cmap='gray')
        axes[1, 0].set_title(f'Adapt 100%\n{sample["n_adapt_100"]} бит\nPSNR: {sample["psnr_adapt_100"]:.1f} dB', fontsize=9)
        axes[1, 0].axis('off')
        
        # Разница LSB 100%
        diff_lsb = cv2.absdiff(sample['original'], sample['lsb_100'])
        axes[1, 1].imshow(diff_lsb * 30, cmap='hot')
        axes[1, 1].set_title('Разница LSB×30', fontsize=9)
        axes[1, 1].axis('off')
        
        # Разница Adaptive 100%
        diff_adapt = cv2.absdiff(sample['original'], sample['adapt_100'])
        axes[1, 2].imshow(diff_adapt * 30, cmap='hot')
        axes[1, 2].set_title('Разница Adapt×30', fontsize=9)
        axes[1, 2].axis('off')
        
        # Карта адаптации
        norm_map = sample['adapt_map'] / (sample['adapt_map'].max() + 1e-10)
        im = axes[1, 3].imshow(norm_map, cmap='viridis')
        axes[1, 3].set_title('Карта приоритета', fontsize=9)
        axes[1, 3].axis('off')
        plt.colorbar(im, ax=axes[1, 3], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        safe_name = sample['name'].replace('.', '_')
        plt.savefig(f"{plots_dir}/example_fill_{safe_name}.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Сохранён пример: example_fill_{safe_name}.png")
    
    # 5. Boxplot распределения PSNR при 100% заполнении
    plt.figure(figsize=(10, 6))
    data_box = []
    labels_box = []
    
    for ds in valid_datasets:
        if results[ds]['lsb_100']:
            data_box.append(results[ds]['lsb_100'])
            labels_box.append(f'{ds}\nLSB')
        if results[ds]['adapt_100']:
            data_box.append(results[ds]['adapt_100'])
            labels_box.append(f'{ds}\nAdapt')
    
    if data_box:
        plt.boxplot(data_box, tick_labels=labels_box, patch_artist=True,
                    boxprops=dict(facecolor='lightblue', color='blue'),
                    medianprops=dict(color='red', linewidth=2))
        plt.xlabel('Метод / Набор', fontsize=10)
        plt.ylabel('PSNR (dB)', fontsize=11)
        plt.title('Распределение PSNR при 100% заполнении контейнера', 
                  fontsize=12, fontweight='bold')
        plt.grid(axis='y', alpha=0.3, linestyle='--')
        plt.xticks(rotation=25, ha='right')
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/boxplot_100percent.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Сохранён: boxplot_100percent.png")
    
    # ===== ТЕКСТОВЫЙ ОТЧЁТ =====
    output_file = f"{OUTPUT_BASE}/research_fill_comparison.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("ИССЛЕДОВАТЕЛЬСКАЯ ЧАСТЬ: Сравнение при 50% и 100% заполнении\n")
        f.write("="*75 + "\n\n")
        f.write("Параметры эксперимента:\n")
        f.write("  • Адаптивный метод: вариант 1 (локальный градиент)\n")
        f.write("  • Размер блока: 32\n")
        f.write("  • Уровень значимости: α = 0.05\n")
        f.write("  • Тестирование: 50% и 100% от ёмкости контейнера\n\n")
        
        for ds_name in valid_datasets:
            f.write(f"\n{'='*75}\n")
            f.write(f"Набор: {ds_name}\n")
            f.write(f"{'='*75}\n\n")
            
            # LSB
            f.write("🔹 LSB метод:\n")
            for fill, key in [('50%', 'lsb_50'), ('100%', 'lsb_100')]:
                values = results[ds_name][key]
                if values:
                    mean, lo, hi = calculate_confidence_interval(values)
                    f.write(f"   {fill} заполнения:\n")
                    f.write(f"      Средний PSNR: {mean:.4f} dB\n")
                    f.write(f"      95% ДИ: [{lo:.4f}, {hi:.4f}] dB\n")
                    f.write(f"      Стандартное отклонение: {np.std(values, ddof=1):.4f}\n")
                    f.write(f"      Количество образцов: {len(values)}\n\n")
            
            # Adaptive
            f.write("🔹 Адаптивный метод (вариант 1):\n")
            for fill, key in [('50%', 'adapt_50'), ('100%', 'adapt_100')]:
                values = results[ds_name][key]
                if values:
                    mean, lo, hi = calculate_confidence_interval(values)
                    f.write(f"   {fill} заполнения:\n")
                    f.write(f"      Средний PSNR: {mean:.4f} dB\n")
                    f.write(f"      95% ДИ: [{lo:.4f}, {hi:.4f}] dB\n")
                    f.write(f"      Стандартное отклонение: {np.std(values, ddof=1):.4f}\n")
                    f.write(f"      Количество образцов: {len(values)}\n\n")
            
            # Сравнение деградации
            drop_lsb = np.mean(results[ds_name]['lsb_50']) - np.mean(results[ds_name]['lsb_100'])
            drop_adapt = np.mean(results[ds_name]['adapt_50']) - np.mean(results[ds_name]['adapt_100'])
            f.write(f"📊 Деградация PSNR при переходе 50% → 100%:\n")
            f.write(f"   LSB: {drop_lsb:+.4f} dB\n")
            f.write(f"   Adaptive: {drop_adapt:+.4f} dB\n")
            if abs(drop_adapt) < abs(drop_lsb):
                f.write(f"   → Адаптивный метод устойчивее к увеличению нагрузки ✅\n")
            else:
                f.write(f"   → LSB метод показал меньшую деградацию ✅\n")

        f.write("\n📋 СВОДКА ПО МАКСИМАЛЬНОЙ ЁМКОСТИ НАБОРОВ:\n")
        f.write("-"*75 + "\n")
        f.write(f"{'Набор':20s} | {'Метод':12s} | {'Заполнение':10s} | {'Макс. бит':>10s} | {'Ср. бит':>10s}\n")
        f.write("-"*75 + "\n")
        
        for ds_name in valid_datasets:
            for label, cap_key in [('LSB', 'capacity_lsb_50'), ('LSB', 'capacity_lsb_100'),
                                ('Adapt', 'capacity_adapt_50'), ('Adapt', 'capacity_adapt_100')]:
                caps = results[ds_name].get(cap_key, [])
                if caps:
                    fill = '50%' if '50' in cap_key else '100%'
                    max_cap = max(caps)
                    mean_cap = np.mean(caps)
                    f.write(f"{ds_name:20s} | {label:12s} | {fill:10s} | {max_cap:10.0f} | {mean_cap:10.0f}\n")
        f.write("-"*75 + "\n\n")

    print(f"\n✅ Исследовательская часть завершена!")
    print(f"📄 Отчёт: {output_file}")
    print(f"📁 Графики: {plots_dir}/")
    print(f"\n📋 Ключевой вывод:")
    
    # Автоматический вывод
    for ds in valid_datasets:
        drop_lsb = np.mean(results[ds]['lsb_50']) - np.mean(results[ds]['lsb_100'])
        drop_adapt = np.mean(results[ds]['adapt_50']) - np.mean(results[ds]['adapt_100'])
        winner = "Адаптивный" if abs(drop_adapt) < abs(drop_lsb) else "LSB"
        print(f"   • {ds}: при 100% заполнении {winner} метод деградирует медленнее (Δ={abs(drop_lsb):.2f} vs {abs(drop_adapt):.2f} dB)")
    
    return results

def main():
    print("="*80)
    print("ЦИФРОВЫЕ ВОДЯНЫЕ ЗНАКИ")
    print("Задание 2: Анализ и внедрение цифровых водяных знаков")
    print("="*80)
    
    # Запуск исследовательской части
    research_results = run_research_part()
    
    # Запуск GUI приложения
    print("\n" + "="*80)
    print("Запуск графического интерфейса...")
    print("="*80)
    
    root = tk.Tk()
    app = WatermarkApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

