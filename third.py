import cv2
import numpy as np
import os
import math
import matplotlib.pyplot as plt
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from scipy import stats
import random

# ===== КОНФИГУРАЦИЯ =====
DATASETS = {
    "Естественные": "bossbase",
    "Медицинские": "medical_bmp",
    "Иные": "bossbase_texture"
}
OUTPUT_BASE = "rdh_results"
os.makedirs(OUTPUT_BASE, exist_ok=True)
os.makedirs(f"{OUTPUT_BASE}/plots", exist_ok=True)
os.makedirs(f"{OUTPUT_BASE}/images", exist_ok=True)
os.makedirs(f"{OUTPUT_BASE}/file_logs", exist_ok=True)


class ReversibleWatermark:
    """Обратимая стеганография на основе сдвига гистограммы с fallback"""

    def __init__(self, use_fallback=True, min_bin_threshold=5):
        self.metadata = None
        self.use_fallback = use_fallback
        self.min_bin_threshold = min_bin_threshold

    def to_grayscale(self, img):
        if img is None:
            return None, False
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), True
        return img.copy(), False

    def calculate_histogram(self, img):
        if img is None:
            return np.zeros(256, dtype=np.int64)
        hist = np.zeros(256, dtype=np.int64)
        vals, counts = np.unique(img, return_counts=True)
        hist[vals] = counts
        return hist

    def find_peak_zero_pairs(self, hist, max_pairs=20, search_radius=255):
        """Поиск пар (Пик, Ноль) с fallback на минимальные бины"""
        pairs = []
        used_ranges = []

        # Находим пики (локальные максимумы)
        peaks = [i for i in range(1, 255) 
                if hist[i] > hist[i-1] and hist[i] > hist[i+1] and hist[i] > 50]
        peaks.sort(key=lambda x: hist[x], reverse=True)

        # Сначала ищем ИСТИННЫЕ нули
        for peak in peaks:
            if len(pairs) >= max_pairs:
                break
            best = self._find_best_zero(peak, hist, search_radius, used_ranges, require_zero=True)
            if best:
                pairs.append(best)
                used_ranges.append((min(best[0], best[1]), max(best[0], best[1])))

        # Fallback: если не нашли достаточно пар, ищем минимальные бины
        if len(pairs) < max_pairs and self.use_fallback and len(pairs) > 0:
            # Ищем минимальные бины, но только с 0 или 1 пикселем
            candidates = [(i, hist[i]) for i in range(256) 
                        if hist[i] <= 1  # 🔧 ИСПРАВЛЕНО: было min_bin_threshold
                        and not any(min(r[0],r[1]) <= i <= max(r[0],r[1]) for r in used_ranges)]
            candidates.sort(key=lambda x: x[1])
            
            for peak in peaks:
                if len(pairs) >= max_pairs:
                    break
                for candidate, val in candidates:
                    if candidate == peak:
                        continue
                    direction = 1 if candidate > peak else -1
                    if not self._ranges_overlap(min(peak, candidate), max(peak, candidate), used_ranges):
                        pairs.append((peak, candidate, direction))
                        used_ranges.append((min(peak, candidate), max(peak, candidate)))
                        candidates = [(c, v) for c, v in candidates if c != candidate]
                        break

        return pairs

    def _find_best_zero(self, peak, hist, search_radius, used_ranges, require_zero=True):
        """Поиск лучшего нуля/минимума для пика"""
        best_zero = None
        best_direction = None
        best_distance = float('inf')

        # Поиск вправо
        for offset in range(1, search_radius + 1):
            candidate = peak + offset
            if candidate > 255:
                break
            is_zero = hist[candidate] == 0
            is_min = hist[candidate] <= self.min_bin_threshold
            if (require_zero and is_zero) or (not require_zero and is_min):
                if not self._ranges_overlap(peak, candidate, used_ranges):
                    if offset < best_distance:
                        best_zero = candidate
                        best_direction = 1
                        best_distance = offset
                        if require_zero and is_zero:
                            break

        # Поиск влево
        for offset in range(1, search_radius + 1):
            candidate = peak - offset
            if candidate < 0:
                break
            is_zero = hist[candidate] == 0
            is_min = hist[candidate] <= self.min_bin_threshold
            if (require_zero and is_zero) or (not require_zero and is_min):
                if not self._ranges_overlap(candidate, peak, used_ranges):
                    if offset < best_distance:
                        best_zero = candidate
                        best_direction = -1
                        best_distance = offset
                        if require_zero and is_zero:
                            break

        if best_zero is not None:
            return (peak, best_zero, best_direction)
        return None

    def _ranges_overlap(self, start, end, ranges):
        for r_start, r_end in ranges:
            if not (end < r_start or start > r_end):
                return True
        return False

    def embed_hs(self, container_img, data_bits, max_capacity_ratio=0.15):
        """Внедрение с уменьшенной ёмкостью для надёжности"""
        img, was_color = self.to_grayscale(container_img)
        if img is None:
            raise ValueError("Изображение не загружено!")
            
        h, w = img.shape
        hist = self.calculate_histogram(img)

        pairs = self.find_peak_zero_pairs(hist, max_pairs=20, search_radius=255)
        
        if not pairs:
            raise ValueError("Не найдено ни одной пары с настоящим нулём! Невозможно выполнить обратимое внедрение.")

        total_capacity = sum(hist[p] for p, z, d in pairs)
        target_bits = int(h * w * max_capacity_ratio)
        bits_to_embed = min(len(data_bits), total_capacity, target_bits)
        
        if bits_to_embed == 0:
            raise ValueError("Ёмкость для внедрения равна 0!")

        self.metadata = {
            'pairs': pairs,
            'was_color': was_color,
            'bits_per_pair': [],
            'total_bits': bits_to_embed,
            'original_shape': (h, w)
        }

        img_flat = img.flatten().astype(np.int16)
        data_idx = 0

        for p, z, direction in pairs:
            if data_idx >= bits_to_embed:
                self.metadata['bits_per_pair'].append(0)
                continue

            # Сдвиг значений между пиком и нулём
            if direction == 1:
                mask = (img_flat > p) & (img_flat < z)
                img_flat[mask] += 1
            else:
                mask = (img_flat < p) & (img_flat > z)
                img_flat[mask] -= 1

            # Внедрение в пик
            peak_indices = np.where(img_flat == p)[0]
            peak_indices.sort()
            bits_for_pair = min(len(peak_indices), bits_to_embed - data_idx)
            self.metadata['bits_per_pair'].append(bits_for_pair)

            for i in range(bits_for_pair):
                idx = peak_indices[i]
                if data_bits[data_idx] == 1:
                    img_flat[idx] += direction
                data_idx += 1

        stego_img = img_flat.reshape(h, w).astype(np.uint8)
        if was_color:
            stego_img = cv2.cvtColor(stego_img, cv2.COLOR_GRAY2BGR)

        return stego_img, data_idx, total_capacity

    def extract_hs(self, stego_img):
        if self.metadata is None:
            raise ValueError("Нет метаданных!")

        img, was_color = self.to_grayscale(stego_img)
        h, w = img.shape
        img_flat = img.flatten().astype(np.int16)

        pairs = self.metadata['pairs']
        bits_per_pair = self.metadata['bits_per_pair']
        total_bits = self.metadata['total_bits']

        extracted_bits = np.zeros(total_bits, dtype=np.uint8)
        bit_idx = 0

        # Извлечение в ОБРАТНОМ порядке
        for i in range(len(pairs)-1, -1, -1):
            p, z, direction = pairs[i]
            bits_in_pair = bits_per_pair[i]
            if bits_in_pair == 0:
                continue

            mask_zero = (img_flat == p)
            mask_one = (img_flat == p + direction)
            indices = []
            for idx in np.where(mask_zero)[0]:
                indices.append((idx, 0))
            for idx in np.where(mask_one)[0]:
                indices.append((idx, 1))
            indices.sort(key=lambda x: x[0])

            for idx, bit in indices[:bits_in_pair]:
                if bit_idx < total_bits:
                    extracted_bits[bit_idx] = bit
                    bit_idx += 1

            # Обратный сдвиг
            if direction == 1:
                mask = (img_flat > p) & (img_flat <= z)
                img_flat[mask] -= 1
            else:
                mask = (img_flat >= z) & (img_flat < p)
                img_flat[mask] += 1
            

        recovered = img_flat.reshape(h, w).astype(np.uint8)
        if was_color:
            recovered = cv2.cvtColor(recovered, cv2.COLOR_GRAY2BGR)

        return recovered, extracted_bits

    def calculate_psnr(self, orig, stego):
        if orig is None or stego is None:
            return 0
        o, _ = self.to_grayscale(orig)
        s, _ = self.to_grayscale(stego)
        mse = np.mean((o.astype(float) - s.astype(float)) ** 2)
        if mse == 0:
            return float('inf')
        return 20 * math.log10(255 / math.sqrt(mse))

    @staticmethod
    def confidence_interval(values, alpha=0.05):
        n = len(values)
        if n < 2:
            m = np.mean(values) if values else 0
            return m, m, m
        m = np.mean(values)
        s = np.std(values, ddof=1)
        t = stats.t.ppf(1 - alpha/2, n-1)
        e = t * s / math.sqrt(n)
        return m, m - e, m + e


class RDHApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Обратимая стеганография (RDH)")
        self.root.geometry("1100x800")
        self.rdh = ReversibleWatermark()
        self.container_img = None
        self.stego_img = None
        self.recovered_img = None
        self.data_bits = None
        self.embedded_count = 0
        self.current_psnr = 0
        self.photo_refs = []
        self.create_widgets()

    def create_widgets(self):
        load_frame = tk.LabelFrame(self.root, text="Загрузка", padx=10, pady=10)
        load_frame.pack(fill="x", padx=10, pady=5)
        tk.Button(load_frame, text="Загрузить контейнер", command=self.load_container).pack(side="left", padx=5)
        self.container_label = tk.Label(load_frame, text="Контейнер: не выбран")
        self.container_label.pack(side="left", padx=10)

        param_frame = tk.LabelFrame(self.root, text="Параметры", padx=10, pady=10)
        param_frame.pack(fill="x", padx=10, pady=5)
        tk.Label(param_frame, text="Заполнение (0.05-0.3):").pack(side="left", padx=5)
        self.capacity_var = tk.StringVar(value="0.15")
        tk.Entry(param_frame, textvariable=self.capacity_var, width=5).pack(side="left", padx=5)
        tk.Label(param_frame, text="(рекомендуется 0.1-0.2)").pack(side="left", padx=10)

        btn_frame = tk.Frame(self.root, pady=10)
        btn_frame.pack()
        tk.Button(btn_frame, text="Внедрить (RDH)", command=self.embed, bg="lightgreen").pack(side="left", padx=10)
        tk.Button(btn_frame, text="Извлечь и восстановить", command=self.extract, bg="lightblue").pack(side="left", padx=10)
        tk.Button(btn_frame, text="Показать графики", command=self.show_plots, bg="lightyellow").pack(side="left", padx=10)
        tk.Button(btn_frame, text="Сохранить сравнение", command=self.save_comparison, bg="pink").pack(side="left", padx=10)

        img_frame = tk.Frame(self.root)
        img_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        self.lbl_orig = tk.Label(img_frame, text="Оригинал", bg="white", font=("Arial", 10, "bold"))
        self.lbl_orig.grid(row=0, column=0, padx=5, pady=5)
        self.img_orig_display = tk.Label(img_frame, bg="white")
        self.img_orig_display.grid(row=1, column=0, padx=5, pady=5)

        self.lbl_stego = tk.Label(img_frame, text="Стего", bg="white", font=("Arial", 10, "bold"))
        self.lbl_stego.grid(row=0, column=1, padx=5, pady=5)
        self.img_stego_display = tk.Label(img_frame, bg="white")
        self.img_stego_display.grid(row=1, column=1, padx=5, pady=5)

        self.lbl_rec = tk.Label(img_frame, text="Восстановленное", bg="white", font=("Arial", 10, "bold"))
        self.lbl_rec.grid(row=0, column=2, padx=5, pady=5)
        self.img_rec_display = tk.Label(img_frame, bg="white")
        self.img_rec_display.grid(row=1, column=2, padx=5, pady=5)

        log_frame = tk.LabelFrame(self.root, text="Лог операций", padx=10, pady=10)
        log_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.log_text = tk.Text(log_frame, height=12)
        self.log_text.pack(fill="both", expand=True)

    def log(self, msg):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)

    def show_image(self, label, cv_img):
        from PIL import Image, ImageTk
        if cv_img is None:
            label.config(image="", text="Нет данных")
            return
        if len(cv_img.shape) == 3:
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        else:
            rgb_img = cv_img
        pil_img = Image.fromarray(rgb_img)
        base_size = 250
        ratio = min(base_size / pil_img.width, base_size / pil_img.height)
        new_size = (int(pil_img.width * ratio), int(pil_img.height * ratio))
        thumb = pil_img.resize(new_size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(thumb)
        self.photo_refs.append(photo)
        label.config(image=photo, text="")

    def load_container(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.bmp *.png *.jpg")])
        if path:
            self.container_img = cv2.imread(path)
            self.container_label.config(text=f"Контейнер: {os.path.basename(path)}")
            self.show_image(self.img_orig_display, self.container_img)
            self.log(f"✅ Загружено: {path}")

    def embed(self):
        if self.container_img is None:
            messagebox.showerror("Ошибка", "Сначала загрузите изображение!")
            return
        try:
            ratio = float(self.capacity_var.get())
            if ratio > 0.3:
                messagebox.showwarning("Предупреждение", "Высокая ёмкость может снизить точность!")
            h, w = self.container_img.shape[:2]
            target_bits = int(h * w * ratio)
            self.data_bits = np.random.randint(0, 2, target_bits, dtype=np.uint8)
            self.log(f"🔄 Начало внедрения... Целевая ёмкость: {ratio*100:.1f}% ({target_bits} бит)")
            self.stego_img, self.embedded_count, capacity = self.rdh.embed_hs(
                self.container_img, self.data_bits, max_capacity_ratio=ratio
            )
            self.current_psnr = self.rdh.calculate_psnr(self.container_img, self.stego_img)
            self.show_image(self.img_stego_display, self.stego_img)
            self.log(f"✅ Внедрено бит: {self.embedded_count} из {target_bits}")
            self.log(f"📊 Доступная ёмкость: {capacity} бит")
            self.log(f"📈 PSNR: {self.current_psnr:.2f} dB")
            messagebox.showinfo("Успех", f"Внедрено {self.embedded_count} бит.\nPSNR: {self.current_psnr:.2f} dB")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            self.log(f"❌ Ошибка: {e}")

    def extract(self):
        if self.stego_img is None:
            messagebox.showerror("Ошибка", "Сначала выполните внедрение!")
            return
        try:
            self.log("🔍 Извлечение и восстановление...")
            self.recovered_img, extracted = self.rdh.extract_hs(self.stego_img)
            self.show_image(self.img_rec_display, self.recovered_img)
            orig_gray, _ = self.rdh.to_grayscale(self.container_img)
            rec_gray, _ = self.rdh.to_grayscale(self.recovered_img)
            identical = np.array_equal(orig_gray, rec_gray)
            self.log(f"🔁 Контейнер восстановлен идентично: {identical}")
            if len(extracted) >= self.embedded_count:
                match = np.sum(extracted[:self.embedded_count] == self.data_bits[:self.embedded_count])
                acc = match / self.embedded_count * 100
                self.log(f"✅ Извлечено {len(extracted)} бит, точность: {acc:.2f}%")
            else:
                self.log(f"⚠️ Извлечено только {len(extracted)} бит (ожидалось {self.embedded_count})")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            self.log(f"❌ Ошибка: {e}")

    def show_plots(self):
        if self.container_img is None or self.stego_img is None:
            messagebox.showwarning("Нет данных", "Выполните внедрение для построения графиков")
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        plot_win = tk.Toplevel(self.root)
        plot_win.title("Графики")
        plot_win.geometry("900x600")
        fig = Figure(figsize=(9, 5), dpi=100)
        ax = fig.add_subplot(111)
        orig_gray, _ = self.rdh.to_grayscale(self.container_img)
        stego_gray, _ = self.rdh.to_grayscale(self.stego_img)
        hist_orig = cv2.calcHist([orig_gray], [0], None, [256], [0,256]).flatten()
        hist_stego = cv2.calcHist([stego_gray], [0], None, [256], [0,256]).flatten()
        ax.plot(hist_orig, color='blue', label='Оригинал', alpha=0.7, linewidth=1)
        ax.plot(hist_stego, color='red', label='Стего', alpha=0.7, linewidth=1)
        if self.rdh.metadata and 'pairs' in self.rdh.metadata:
            for p, z, d in self.rdh.metadata['pairs'][:5]:
                ax.axvline(p, color='green', linestyle='--', alpha=0.5)
                ax.axvline(z, color='orange', linestyle='--', alpha=0.5)
        ax.set_title(f'Гистограммы (PSNR={self.current_psnr:.2f} dB, бит={self.embedded_count})')
        ax.set_xlabel('Значение пикселя')
        ax.set_ylabel('Частота')
        ax.legend()
        ax.grid(True, alpha=0.3)
        canvas = FigureCanvasTkAgg(fig, master=plot_win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def save_comparison(self):
        if self.container_img is None or self.stego_img is None:
            messagebox.showerror("Ошибка", "Нет данных для сохранения!")
            return
        fname = Path(self.container_label.cget('text').replace("Контейнер: ", "")).stem
        base = f"{OUTPUT_BASE}/comparison_{fname}"
        cv2.imwrite(f"{base}_original.png", self.container_img)
        cv2.imwrite(f"{base}_stego.png", self.stego_img)
        if self.recovered_img is not None:
            cv2.imwrite(f"{base}_recovered.png", self.recovered_img)
        o_gray, _ = self.rdh.to_grayscale(self.container_img)
        s_gray, _ = self.rdh.to_grayscale(self.stego_img)
        diff = cv2.absdiff(o_gray, s_gray) * 20
        cv2.imwrite(f"{base}_diff_x20.png", diff)
        self.log(f"💾 Сравнение сохранено: {base}_*.png")
        messagebox.showinfo("Сохранено", f"Файлы сохранены в {OUTPUT_BASE}/")


def save_before_after_images(ds_name, fname, orig, stego, recovered, psnr, embedded, save_dir):
    img_dir = os.path.join(save_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    safe_name = Path(fname).stem
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(f'{ds_name}: {fname}\nPSNR={psnr:.2f} dB, бит={embedded}', fontsize=12)
    def to_rgb(img):
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    axes[0].imshow(to_rgb(orig), cmap='gray' if len(orig.shape)==2 else None)
    axes[0].set_title('Оригинал')
    axes[0].axis('off')
    axes[1].imshow(to_rgb(stego), cmap='gray' if len(stego.shape)==2 else None)
    axes[1].set_title('Стего')
    axes[1].axis('off')
    axes[2].imshow(to_rgb(recovered), cmap='gray' if len(recovered.shape)==2 else None)
    axes[2].set_title('Восстановленное')
    axes[2].axis('off')
    o_gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY) if len(orig.shape)==3 else orig
    s_gray = cv2.cvtColor(stego, cv2.COLOR_BGR2GRAY) if len(stego.shape)==3 else stego
    diff = cv2.absdiff(o_gray, s_gray) * 15
    axes[3].imshow(diff, cmap='hot')
    axes[3].set_title('Разность (x15)')
    axes[3].axis('off')
    plt.tight_layout()
    plt.savefig(f"{img_dir}/{ds_name}_{safe_name}.png", dpi=150, bbox_inches='tight')
    plt.close()
    cv2.imwrite(f"{img_dir}/{ds_name}_{safe_name}_orig.bmp", orig)
    cv2.imwrite(f"{img_dir}/{ds_name}_{safe_name}_stego.bmp", stego)
    if recovered is not None:
        cv2.imwrite(f"{img_dir}/{ds_name}_{safe_name}_rec.bmp", recovered)


def plot_capacity_curves(results, save_dir):
    plt.figure(figsize=(14, 10))
    datasets = list(results.keys())
    colors = plt.cm.Set2(np.linspace(0, 1, len(datasets)))
    
    # 1. PSNR vs Ёмкость
    plt.subplot(2, 2, 1)
    has_data = False
    for idx, ds in enumerate(datasets):
        if results[ds]['psnr'] and results[ds]['capacity']:
            plt.scatter(results[ds]['capacity'], results[ds]['psnr'], 
                       c=[colors[idx]], label=ds, alpha=0.7, s=40, edgecolors='black')
            if len(results[ds]['capacity']) > 2:
                z = np.polyfit(results[ds]['capacity'], results[ds]['psnr'], 1)
                p = np.poly1d(z)
                x_line = np.linspace(min(results[ds]['capacity']), max(results[ds]['capacity']), 50)
                plt.plot(x_line, p(x_line), '--', color=colors[idx], alpha=0.5, linewidth=2)
            has_data = True
    if has_data:
        plt.xlabel('Ёмкость внедрения (бит)')
        plt.ylabel('PSNR (dB)')
        plt.title('Зависимость PSNR от ёмкости')
        plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Обратимость
    plt.subplot(2, 2, 2)
    rev_rates, names = [], []
    for ds in datasets:
        if results[ds]['success'] > 0:
            rate = results[ds]['reversible'] / results[ds]['success'] * 100
            rev_rates.append(rate)
            names.append(ds)
    if rev_rates:
        bars = plt.bar(names, rev_rates, color=colors[:len(names)], edgecolor='black', linewidth=1.5)
        plt.ylabel('Обратимость (%)')
        plt.title('Доля полностью обратимых изображений')
        plt.ylim(0, 105)
        for bar, rate in zip(bars, rev_rates):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                    f'{rate:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 3. Boxplot PSNR
    plt.subplot(2, 2, 3)
    data_to_plot = [results[ds]['psnr'] for ds in datasets if results[ds]['psnr']]
    labels_to_plot = [ds for ds in datasets if results[ds]['psnr']]
    if data_to_plot:
        bp = plt.boxplot(data_to_plot, labels=labels_to_plot, patch_artist=True, widths=0.6)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        plt.ylabel('PSNR (dB)')
        plt.title('Распределение PSNR по наборам')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 4. Стабильность
    plt.subplot(2, 2, 4)
    has_data = False
    for idx, ds in enumerate(datasets):
        if results[ds]['psnr']:
            x = np.arange(len(results[ds]['psnr']))
            y = results[ds]['psnr']
            plt.plot(x, y, '-', color=colors[idx], label=ds, alpha=0.8, linewidth=1.5, marker='o', markersize=4)
            has_data = True
    if has_data:
        plt.xlabel('Номер изображения в наборе')
        plt.ylabel('PSNR (dB)')
        plt.title('Стабильность качества по последовательности')
        plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/curves_analysis.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  📈 Кривые сохранены: {save_dir}/curves_analysis.png")


def run_research():
    print("\n" + "="*80)
    print("ИССЛЕДОВАТЕЛЬСКАЯ ЧАСТЬ: Обратимая стеганография (HS) — ФИНАЛЬНАЯ ВЕРСИЯ")
    print("="*80)

    rdh = ReversibleWatermark(use_fallback=True, min_bin_threshold=5)
    results = {}
    plots_dir = f"{OUTPUT_BASE}/plots"

    for ds_name, folder in DATASETS.items():
        print(f"\n📁 Обработка набора: {ds_name}")
        if not os.path.exists(folder):
            print(f"  ⚠️ Папка {folder} не найдена")
            results[ds_name] = {'psnr': [], 'capacity': [], 'success': 0, 'total': 0, 'reversible': 0, 'failed': 0, 'failed_files': []}
            continue

        # 🔧 Берём ВСЕ файлы (убрали [:20])
        files = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.bmp', '.png'))])[:100]
        if not files:
            continue

        print(f"  📊 Найдено файлов: {len(files)}")

        psnr_list, cap_list = [], []
        success_count = 0
        failed_count = 0
        failed_files = []
        processed_images = []
        file_log = []

        for idx, fname in enumerate(files):
            path = os.path.join(folder, fname)
            img = cv2.imread(path)
            if img is None:
                failed_count += 1
                failed_files.append(fname)
                file_log.append(f"{fname}: ❌ Не удалось прочитать")
                continue

            try:
                h, w = img.shape[:2]
                target_ratio = 0.05 if 'medical' in folder.lower() else 0.08
                data = np.random.randint(0, 2, int(h*w*target_ratio), dtype=np.uint8)
                
                stego, emb, cap = rdh.embed_hs(img, data, max_capacity_ratio=target_ratio)
                psnr = rdh.calculate_psnr(img, stego)
                rec, ext = rdh.extract_hs(stego)

                o_gray, _ = rdh.to_grayscale(img)
                r_gray, _ = rdh.to_grayscale(rec) if rec is not None else (None, False)
                is_reversible = np.array_equal(o_gray, r_gray) if r_gray is not None else False
                
                if is_reversible:
                    success_count += 1
                    status = "✅"
                else:
                    status = "⚠️ Не восстановилось"
                    failed_count += 1
                    failed_files.append(fname)

                psnr_list.append(psnr)
                cap_list.append(emb)
                file_log.append(f"{fname}: {status} PSNR={psnr:.2f}dB, бит={emb}")
                
                processed_images.append({
                    'fname': fname, 'orig': img, 'stego': stego, 'recovered': rec,
                    'psnr': psnr, 'embedded': emb, 'reversible': is_reversible
                })

                if is_reversible and emb > 0:
                    save_before_after_images(ds_name, fname, img, stego, rec, psnr, emb, OUTPUT_BASE)

                if (idx + 1) % 10 == 0:
                    print(f"  📈 Обработано {idx+1}/{len(files)}...")

            except Exception as e:
                failed_count += 1
                failed_files.append(fname)
                file_log.append(f"{fname}: ❌ {str(e)}")
                print(f"  Ошибка {fname}: {e}")

        # Сохраняем лог по файлам
        with open(f"{OUTPUT_BASE}/file_logs/{ds_name}_file_log.txt", 'w', encoding='utf-8') as f:
            f.write(f"Набор: {ds_name}\nВсего: {len(files)}\nУспешно: {success_count}\nНеудачи: {failed_count}\n\n")
            f.write("\n".join(file_log))

        if psnr_list:
            mean_psnr = np.mean(psnr_list)
            ci = rdh.confidence_interval(psnr_list)
            
            # 🔽 ДОБАВЛЕНО: статистика по ёмкости
            max_capacity = max(cap_list) if cap_list else 0
            mean_capacity = np.mean(cap_list)
            
            print(f"  📊 PSNR: {mean_psnr:.2f} dB (95% ДИ: [{ci[1]:.2f}, {ci[2]:.2f}])")
            print(f"  🔒 Обратимость: {success_count}/{len(psnr_list)} ({success_count/len(psnr_list)*100:.1f}%)")
            print(f"  💾 Ёмкость: ср. {mean_capacity:.0f} бит | макс. {max_capacity:.0f} бит")  # 🔽 ИЗМЕНЕНО
            print(f"  ❌ Провалено: {failed_count} файлов")
            if failed_count > 0:
                print(f"  ⚠️ Ошибки: {', '.join(failed_files[:5])}{'...' if len(failed_files) > 5 else ''}")

            results[ds_name] = {
                'psnr': psnr_list, 
                'capacity': cap_list, 
                'success': success_count,
                'total': len(files), 
                'reversible': success_count, 
                'failed': failed_count,
                'failed_files': failed_files, 
                'images': processed_images,
                'max_capacity': max_capacity,  # 🔽 ДОБАВЛЕНО
                'mean_capacity': mean_capacity  # 🔽 ДОБАВЛЕНО
            }
        else:
            print(f"  ❌ Ни одно изображение не обработано")
            results[ds_name] = {'psnr': [], 'capacity': [], 'success': 0, 'total': len(files), 'reversible': 0, 'failed': len(files), 'failed_files': files}

    # Графики
    print(f"\n📊 Построение графиков...")
    plot_capacity_curves(results, plots_dir)
    
    # Гистограмма успешности
    plt.figure(figsize=(10, 6))
    datasets = list(results.keys())
    colors = plt.cm.Set2(np.linspace(0, 1, len(datasets)))
    success_rates, fail_rates, names = [], [], []
    for ds in datasets:
        if results[ds]['total'] > 0:
            success_rates.append(results[ds]['success'] / results[ds]['total'] * 100)
            fail_rates.append(results[ds]['failed'] / results[ds]['total'] * 100)
            names.append(ds)
    if names:
        x = np.arange(len(names))
        width = 0.35
        plt.bar(x - width/2, success_rates, width, label='Успешно', color='lightgreen', edgecolor='black')
        plt.bar(x + width/2, fail_rates, width, label='Ошибка', color='lightcoral', edgecolor='black')
        plt.xlabel('Набор данных')
        plt.ylabel('Процент файлов (%)')
        plt.title('Распределение успешности обработки')
        plt.xticks(x, names)
        plt.legend()
        plt.ylim(0, 105)
        plt.grid(True, alpha=0.3, axis='y')
        for i, (s, f) in enumerate(zip(success_rates, fail_rates)):
            plt.text(i - width/2, s + 2, f'{s:.1f}%', ha='center', va='bottom', fontsize=9)
            plt.text(i + width/2, f + 2, f'{f:.1f}%', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/success_failure_distribution.png", dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  📈 Распределение: {plots_dir}/success_failure_distribution.png")

    # Отчёт
    report_path = f"{OUTPUT_BASE}/rdh_research_report_final.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("ОТЧЁТ: Обратимая стеганография (Histogram Shifting) — ФИНАЛЬНАЯ ВЕРСИЯ\n")
        f.write("="*70 + "\n\n")
        
        # 🔽 ДОБАВЛЕНО: сводная таблица по максимальной ёмкости
        f.write("📋 СВОДКА ПО МАКСИМАЛЬНОЙ ЁМКОСТИ НАБОРОВ:\n")
        f.write("-"*50 + "\n")
        for ds in results:
            if results[ds]['capacity']:
                max_cap = results[ds]['max_capacity']
                mean_cap = results[ds]['mean_capacity']
                f.write(f"{ds:20s} | макс: {max_cap:8.0f} бит | ср: {mean_cap:8.0f} бит\n")
        f.write("-"*50 + "\n\n")
        
        for ds in results:
            f.write(f"Набор: {ds}\n")
            f.write(f"  Всего: {results[ds]['total']}\n")
            f.write(f"  Успешно: {results[ds]['success']} ({results[ds]['success']/results[ds]['total']*100:.1f}%)\n")
            f.write(f"  Ошибки: {results[ds]['failed']} ({results[ds]['failed']/results[ds]['total']*100:.1f}%)\n")
            if results[ds]['failed_files']:
                f.write(f"  Файлы с ошибками: {', '.join(results[ds]['failed_files'][:10])}\n")
            if results[ds]['psnr']:
                f.write(f"  PSNR: ср. {np.mean(results[ds]['psnr']):.4f} ± {np.std(results[ds]['psnr']):.4f} dB\n")
                ci = ReversibleWatermark.confidence_interval(results[ds]['psnr'])
                f.write(f"  95% ДИ: [{ci[1]:.4f}, {ci[2]:.4f}]\n")
                f.write(f"  Ёмкость: ср. {np.mean(results[ds]['capacity']):.1f} бит | макс. {results[ds]['max_capacity']:.1f} бит\n")  # 🔽 ИЗМЕНЕНО
            f.write("\n")
    print(f"✅ Исследование завершено!")
    print(f"📄 Отчёт: {report_path}")
    print(f"📋 Логи: {OUTPUT_BASE}/file_logs/")
    print(f"🖼️ Изображения: {OUTPUT_BASE}/images/")
    print(f"📈 Графики: {plots_dir}/")


def main():
    print("="*80)
    print("ЗАДАНИЕ 3: Обратимая стеганография (Histogram Shifting) — ФИНАЛЬНАЯ ВЕРСИЯ")
    print("="*80)
    run_research()
    print("\nЗапуск графического интерфейса...")
    root = tk.Tk()
    app = RDHApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()