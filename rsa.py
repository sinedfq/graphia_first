#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ЗАДАНИЕ 4: Программное средство стегоанализа растровых файлов
Методы: Хи-квадрат (χ²), RS-анализ, AUMP-детектор
Автор: Хухарев Денис
"""

# ===== ИМПОРТЫ =====

try:
    from numpy import trapz
except ImportError:
    from scipy.integrate import trapezoid as trapz  # NumPy 2.0+
    
import cv2
import numpy as np
import os
import math
import random
from pathlib import Path
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import csv
import json
from datetime import datetime

# ===== КОНФИГУРАЦИЯ =====
CONFIG = {
    "DATASETS": {
        "Естественные": "bossbase",
        "Медицинские": "medical_bmp", 
        "Иные": "bossbase_texture"
    },
    "OUTPUT_BASE": "stegoanalysis_results",
    "IMAGE_SIZE": 250,  # Размер превью в GUI
    "CHI2_BLOCKS": 4,   # Количество частей для χ² анализа
    "RS_GROUP_SIZE": 4, # Размер группы для RS
    "AUMP_PARAMS": {"m": 16, "d": 2, "sig_th": 1.0, "beta_threshold": 0.01},
    "RESEARCH_SAMPLES": 100,  # Количество файлов на набор для исследования
    "ALPHA": 0.05  # Уровень значимости для ДИ
}

# Создаём папки для результатов
os.makedirs(CONFIG["OUTPUT_BASE"], exist_ok=True)
os.makedirs(f"{CONFIG['OUTPUT_BASE']}/plots", exist_ok=True)
os.makedirs(f"{CONFIG['OUTPUT_BASE']}/images", exist_ok=True)
os.makedirs(f"{CONFIG['OUTPUT_BASE']}/reports", exist_ok=True)


# ===== КЛАССЫ СТЕГОАНАЛИЗА =====

class ChiSquareAnalyzer:
    """Хи-квадрат анализ для LSB-стеганографии"""
    
    def __init__(self, block_size=8, n_parts=4):
        self.block_size = block_size
        self.n_parts = n_parts
    
    def analyze(self, image_path, analyze_parts=True):
        """Полный анализ изображения"""
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        h, w = gray.shape
        
        result = {
            'chi2_total': None,
            'p_value': None,
            'verdict': None,
            'hist_original': None,
            'hist_pairs': None,
            'parts': [] if analyze_parts else None
        }
        
        # Гистограмма оригинала
        result['hist_original'] = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        
        # Анализ пар значений (2k, 2k+1)
        hist = np.bincount(gray.flatten(), minlength=256)
        pairs_diff = []
        for k in range(128):
            pairs_diff.append(abs(hist[2*k] - hist[2*k+1]))
        result['hist_pairs'] = np.array(pairs_diff)
        
        # χ² статистика
        chi2, p_val = self._calculate_chi2(gray)
        result['chi2_total'] = chi2
        result['p_value'] = p_val
        
        # Вердикт
        if p_val < 0.01:
            result['verdict'] = "🔴 ВЫСОКАЯ вероятность стего"
            result['confidence'] = 95
        elif p_val < 0.05:
            result['verdict'] = "🟡 Вероятно стего"
            result['confidence'] = 70
        else:
            result['verdict'] = "🟢 Чистое изображение"
            result['confidence'] = max(10, (1 - p_val) * 100)
        
        # Анализ по частям
        if analyze_parts and self.n_parts > 1:
            part_h, part_w = h // self.n_parts, w // self.n_parts
            for i in range(self.n_parts):
                for j in range(self.n_parts):
                    block = gray[i*part_h:(i+1)*part_h, j*part_w:(j+1)*part_w]
                    c2, pv = self._calculate_chi2(block)
                    result['parts'].append({
                        'pos': (i, j),
                        'chi2': c2,
                        'p_value': pv,
                        'suspicious': pv < 0.05
                    })
        
        return result
    
    def _calculate_chi2(self, block):
        """Расчёт χ² для блока"""
        hist = np.bincount(block.flatten(), minlength=256)
        chi2 = 0
        
        for k in range(128):
            obs_even, obs_odd = hist[2*k], hist[2*k + 1]
            expected = (obs_even + obs_odd) / 2
            if expected > 0:
                chi2 += (obs_even - expected)**2 / expected
                chi2 += (obs_odd - expected)**2 / expected
        
        p_value = 1 - stats.chi2.cdf(chi2, df=128)
        return chi2, p_value
    
    def plot_histograms(self, result, save_path=None):
        """Построение гистограмм для отчёта"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle('Хи-квадрат анализ', fontsize=14, fontweight='bold')
        
        # Оригинальная гистограмма
        axes[0].plot(result['hist_original'], color='blue', linewidth=0.5)
        axes[0].set_title('Гистограмма яркости')
        axes[0].set_xlabel('Значение пикселя')
        axes[0].set_ylabel('Частота')
        axes[0].grid(alpha=0.3)
        
        # Пары значений
        axes[1].bar(range(128), result['hist_pairs'], color='green', alpha=0.7)
        axes[1].set_title('Разница пар (2k, 2k+1)')
        axes[1].set_xlabel('Пара k')
        axes[1].set_ylabel('|N(2k) - N(2k+1)|')
        axes[1].grid(alpha=0.3)
        
        # Карта частей
        if result['parts']:
            matrix = np.zeros((self.n_parts, self.n_parts))
            for p in result['parts']:
                i, j = p['pos']
                matrix[i, j] = p['p_value']
            im = axes[2].imshow(matrix, cmap='RdYlGn_r', interpolation='nearest')
            axes[2].set_title('p-value по частям')
            axes[2].set_xlabel('Колонка')
            axes[2].set_ylabel('Строка')
            plt.colorbar(im, ax=axes[2], label='p-value')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 График χ² сохранён: {save_path}")
        plt.close()
        return fig


class RSAnalyzer:
    """RS-анализ (Regular/Singular groups)"""
    
    def __init__(self, group_size=4):
        self.group_size = group_size
        self.masks = [
            np.array([0, 1, 1, 0]),  # M
            np.array([1, 0, 0, 1])   # -M
        ]
    
    def analyze(self, image_path):
        """Основной анализ"""
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        gray = gray.astype(np.int16)
        h, w = gray.shape
        
        results = {}
        for mask_idx, mask in enumerate(self.masks):
            R, S, U = self._count_groups(gray, mask)
            total = R + S + U
            results[f'mask_{mask_idx}'] = {
                'R': R, 'S': S, 'U': U,
                'R_pct': R/total*100 if total > 0 else 0,
                'S_pct': S/total*100 if total > 0 else 0,
                'U_pct': U/total*100 if total > 0 else 0
            }
        
        # Оценка процента внедрения
        embedding = self._estimate_embedding(results)
        
        # Интерпретация по заданию
        if embedding < 1:
            verdict = "❌ 0% - встраивание не обнаружено"
            confidence = 95
        elif embedding <= 5:
            verdict = f"⚠️ {embedding:.1f}% - вероятно, нет скрытого сообщения"
            confidence = 70 - embedding * 10
        else:
            verdict = f"🔴 {embedding:.1f}% - вероятно, есть скрытая информация"
            confidence = min(95, (embedding - 5) * 8)
        
        return {
            'groups': results,
            'embedding_estimate': embedding,
            'verdict': verdict,
            'confidence': confidence,
            'rs_ratio': results['mask_0']['R_pct'] / (results['mask_0']['S_pct'] + 1e-10)
        }
    
    def _count_groups(self, img, mask):
        """Подсчёт R/S/U групп"""
        h, w = img.shape
        R = S = U = 0
        
        for y in range(h):
            for x in range(0, w - self.group_size, self.group_size):
                block = img[y, x:x+self.group_size]
                f_orig = self._smoothness(block)
                
                # Применяем маску
                modified = block.copy()
                for i in range(self.group_size):
                    if mask[i] == 1:
                        modified[i] = modified[i] ^ 1
                
                f_mod = self._smoothness(modified)
                
                if f_mod > f_orig:
                    R += 1
                elif f_mod < f_orig:
                    S += 1
                else:
                    U += 1
        return R, S, U
    
    def _smoothness(self, block):
        """Метрика гладкости"""
        return np.sum(np.abs(np.diff(block)))
    
    def _estimate_embedding(self, results):
        """Оценка процента внедрения"""
        r0 = results['mask_0']['R_pct']
        s0 = results['mask_0']['S_pct']
        r1 = results['mask_1']['R_pct']
        s1 = results['mask_1']['S_pct']
        
        denom = 2 * (r0 + s0 - r1 - s1)
        if abs(denom) < 1e-10:
            return 0
        p = (r1 - s1) / denom
        return max(0, min(100, abs(p) * 100))
    
    def plot_groups(self, result, save_path=None):
        """Визуализация RS-групп"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('RS-анализ', fontsize=14, fontweight='bold')
        
        # Столбчатая диаграмма
        labels = ['Regular (R)', 'Singular (S)', 'Unusable (U)']
        data0 = [result['groups']['mask_0']['R_pct'], 
                result['groups']['mask_0']['S_pct'],
                result['groups']['mask_0']['U_pct']]
        data1 = [result['groups']['mask_1']['R_pct'],
                result['groups']['mask_1']['S_pct'], 
                result['groups']['mask_1']['U_pct']]
        
        x = np.arange(3)
        width = 0.35
        axes[0].bar(x - width/2, data0, width, label='Маска M', color='skyblue', edgecolor='black')
        axes[0].bar(x + width/2, data1, width, label='Маска -M', color='lightcoral', edgecolor='black')
        axes[0].set_xlabel('Тип группы')
        axes[0].set_ylabel('Процент (%)')
        axes[0].set_title('Распределение групп')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels)
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # График оценки внедрения
        axes[1].axhline(y=1, color='green', linestyle='--', label='Порог 1% (чисто)')
        axes[1].axhline(y=5, color='orange', linestyle='--', label='Порог 5% (подозрительно)')
        axes[1].axvline(x=0.5, color='red', linestyle=':', alpha=0.5)
        axes[1].scatter([0.5], [result['embedding_estimate']], 
                       c='red' if result['embedding_estimate'] > 5 else 'green', 
                       s=100, edgecolors='black', zorder=5)
        axes[1].set_xlim(0, 1)
        axes[1].set_ylim(0, 100)
        axes[1].set_xlabel('Индекс')
        axes[1].set_ylabel('Оценка внедрения (%)')
        axes[1].set_title(f'Результат: {result["embedding_estimate"]:.1f}%')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 График RS сохранён: {save_path}")
        plt.close()
        return fig


class AUMPDetector:
    """AUMP детектор (Asymptotically Uniformly Most Powerful)"""
    
    def __init__(self, m=16, d=2, sig_th=1.0, beta_threshold=0.01):
        self.m = m
        self.d = d
        self.sig_th = sig_th
        self.beta_threshold = beta_threshold
    
    def analyze(self, image_path):
        """Анализ изображения"""
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        X = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        X = X.astype(np.float64)
        
        beta = self._compute_beta(X)
        
        if beta < 0:
            verdict = "⚠️ Ошибка: отрицательный β (шум/артефакты)"
            confidence = 0
        elif beta < self.beta_threshold:
            verdict = f"✅ Чисто (β={beta:.4f} < {self.beta_threshold})"
            confidence = (1 - beta/self.beta_threshold) * 100
        else:
            verdict = f"🔴 Стего обнаружено (β={beta:.4f} ≥ {self.beta_threshold})"
            confidence = min(95, (beta - self.beta_threshold) * 400)
        
        return {
            'beta': beta,
            'threshold': self.beta_threshold,
            'verdict': verdict,
            'confidence': confidence,
            'parameters': {'m': self.m, 'd': self.d, 'sig_th': self.sig_th}
        }
    
    def _compute_beta(self, X):
        """Вычисление β-статистики"""
        h, w = X.shape
        m = self.m
        beta_values = []
        
        for i in range(0, h - m, m):
            for j in range(0, w - m, m):
                block = X[i:i+m, j:j+m]
                predicted = self._predict_block(block)
                error = block - predicted
                variance = np.var(error)
                
                if variance > self.sig_th:
                    beta_val = np.mean(np.abs(error)) / np.sqrt(variance + 1e-10)
                    beta_values.append(beta_val)
        
        return np.median(beta_values) if beta_values else 0
    
    def _predict_block(self, block):
        """Предсказание по соседям"""
        h, w = block.shape
        predicted = np.zeros_like(block)
        
        for i in range(h):
            for j in range(w):
                neighbors = []
                if i > 0: neighbors.append(block[i-1, j])
                if i < h-1: neighbors.append(block[i+1, j])
                if j > 0: neighbors.append(block[i, j-1])
                if j < w-1: neighbors.append(block[i, j+1])
                predicted[i, j] = np.mean(neighbors) if neighbors else block[i, j]
        return predicted
    
    def plot_beta_distribution(self, beta_values, save_path=None):
        """График распределения β"""
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        ax.hist(beta_values, bins=30, edgecolor='black', alpha=0.7, color='purple')
        ax.axvline(x=self.beta_threshold, color='red', linestyle='--', linewidth=2, label=f'Порог: {self.beta_threshold}')
        ax.set_xlabel('Значение β')
        ax.set_ylabel('Частота')
        ax.set_title('Распределение AUMP-статистики')
        ax.legend()
        ax.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 График AUMP сохранён: {save_path}")
        plt.close()
        return fig


# ===== АНАЛИЗ ОШИБОК И ИССЛЕДОВАНИЯ =====

class ResearchAnalyzer:
    """Исследовательская часть: ошибки, ДИ, ROC"""
    
    @staticmethod
    def calculate_errors(y_true, y_pred):
        """Расчёт ошибок 1 и 2 рода"""
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        
        # Type I (False Positive): чисто → стего
        type1 = np.sum((y_true == 0) & (y_pred == 1)) / max(1, np.sum(y_true == 0))
        # Type II (False Negative): стего → чисто
        type2 = np.sum((y_true == 1) & (y_pred == 0)) / max(1, np.sum(y_true == 1))
        
        return {
            'type1': type1,  # α
            'type2': type2,  # β
            'accuracy': np.mean(y_true == y_pred),
            'f1': 2 * (1-type2) * (1-type1) / max(1e-10, (1-type2) + (1-type1))
        }
    
    @staticmethod
    def confidence_interval(value, n, alpha=0.05):
        """Доверительный интервал для доли"""
        if n < 2:
            return value, value, value
        se = math.sqrt(max(0, value * (1 - value)) / n)
        z = stats.norm.ppf(1 - alpha/2)
        margin = z * se
        return value, max(0, value - margin), min(1, value + margin)
    
    @staticmethod
    def plot_roc(methods_data, save_path, title="ROC-кривые"):
        """Построение ROC-кривых для нескольких методов"""
        plt.figure(figsize=(10, 8))
        colors = {'chi2': 'blue', 'rs': 'green', 'aump': 'red'}
        
        for method_name, data in methods_data.items():
            fpr, tpr, thresholds = data
        try:
            auc_val = np.trapz(tpr, fpr)  # NumPy < 2.0
        except AttributeError:
            from scipy.integrate import trapezoid  # или np.trapezoid для NumPy 2.0+
            auc_val = trapezoid(tpr, fpr)
            plt.plot(fpr, tpr, color=colors.get(method_name, 'gray'), 
                    label=f'{method_name.upper()} (AUC={auc_val:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Случайный классификатор')
        plt.xlabel('False Positive Rate (ошибка 1 рода, α)')
        plt.ylabel('True Positive Rate (1 - ошибка 2 рода)')
        plt.title(title)
        plt.legend(loc='lower right')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"📈 ROC сохранён: {save_path}")
    
    @staticmethod
    def plot_error_comparison(results_dict, save_path):
        """Сравнение ошибок по наборам и методам"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Сравнение ошибок детектирования', fontsize=14, fontweight='bold')
        
        datasets = list(results_dict.keys())
        methods = ['chi2', 'rs', 'aump']
        x = np.arange(len(datasets))
        width = 0.25
        
        # Ошибка 1 рода
        for i, method in enumerate(methods):
            values = [results_dict[ds].get(method, {}).get('type1', 0) * 100 for ds in datasets]
            axes[0].bar(x + i*width, values, width, label=method.upper(), alpha=0.8)
        axes[0].set_xlabel('Набор данных')
        axes[0].set_ylabel('Ошибка 1 рода (%)')
        axes[0].set_title('False Positive (чисто → стего)')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(datasets, rotation=45)
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # Ошибка 2 рода
        for i, method in enumerate(methods):
            values = [results_dict[ds].get(method, {}).get('type2', 0) * 100 for ds in datasets]
            axes[1].bar(x + i*width, values, width, label=method.upper(), alpha=0.8)
        axes[1].set_xlabel('Набор данных')
        axes[1].set_ylabel('Ошибка 2 рода (%)')
        axes[1].set_title('False Negative (стего → чисто)')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(datasets, rotation=45)
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"📊 Сравнение ошибок сохранено: {save_path}")


# ===== ГЛАВНОЕ ПРИЛОЖЕНИЕ =====

class StegoAnalyzerApp:
    """Основное GUI приложение"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🔍 Стегоанализ растровых файлов — Задание 4")
        self.root.geometry("1400x900")
        
        # Инициализация анализаторов
        self.chi2 = ChiSquareAnalyzer()
        self.rs = RSAnalyzer()
        self.aump = AUMPDetector(**CONFIG['AUMP_PARAMS'])
        self.research = ResearchAnalyzer()
        
        # Данные
        self.selected_files = []
        self.current_results = {}
        self.photo_refs = []
        
        self._create_widgets()
    
    def _create_widgets(self):
        # === Панель управления ===
        ctrl_frame = tk.LabelFrame(self.root, text="⚙️ Управление", padx=10, pady=10)
        ctrl_frame.pack(fill="x", padx=10, pady=5)
        
        tk.Button(ctrl_frame, text="📁 Выбрать файл(ы)", command=self._select_files, bg="#e3f2fd").pack(side="left", padx=5)
        tk.Button(ctrl_frame, text="🔍 Запустить анализ", command=self._run_analysis, bg="#c8e6c9").pack(side="left", padx=5)
        tk.Button(ctrl_frame, text="📊 Показать графики", command=self._show_plots, bg="#fff9c4").pack(side="left", padx=5)
        tk.Button(ctrl_frame, text="💾 Экспорт результатов", command=self._export_results, bg="#e1bee7").pack(side="left", padx=5)
        tk.Button(ctrl_frame, text="🔬 Исследование", command=self._run_research, bg="#ffccbc").pack(side="left", padx=5)
        
        # Выбор метода
        method_frame = tk.Frame(ctrl_frame)
        method_frame.pack(side="left", padx=20)
        tk.Label(method_frame, text="Метод:").pack(side="left")
        self.method_var = tk.StringVar(value="all")
        for text, val in [("Все", "all"), ("χ²", "chi2"), ("RS", "rs"), ("AUMP", "aump")]:
            tk.Radiobutton(method_frame, text=text, variable=self.method_var, value=val).pack(side="left", padx=3)
        
        # === Список файлов ===
        file_frame = tk.LabelFrame(self.root, text="📄 Выбранные файлы", padx=10, pady=5)
        file_frame.pack(fill="x", padx=10, pady=5)
        
        self.file_list = tk.Listbox(file_frame, height=3, width=120)
        self.file_list.pack(side="left", fill="x", expand=True)
        tk.Button(file_frame, text="✕ Очистить", command=self._clear_files).pack(side="right")
        
        # === Область изображений (до/после) ===
        img_frame = tk.LabelFrame(self.root, text="🖼️ Визуализация", padx=10, pady=10)
        img_frame.pack(fill="x", padx=10, pady=5)
        
        self.lbl_orig = tk.Label(img_frame, text="Оригинал", font=("Arial", 9, "bold"))
        self.lbl_orig.grid(row=0, column=0, padx=10)
        self.img_orig = tk.Label(img_frame, bg="white", relief="sunken")
        self.img_orig.grid(row=1, column=0, padx=10, pady=5)
        
        self.lbl_hist = tk.Label(img_frame, text="Гистограмма", font=("Arial", 9, "bold"))
        self.lbl_hist.grid(row=0, column=1, padx=10)
        self.img_hist = tk.Label(img_frame, bg="white", relief="sunken")
        self.img_hist.grid(row=1, column=1, padx=10, pady=5)
        
        self.lbl_result = tk.Label(img_frame, text="Результат анализа", font=("Arial", 9, "bold"))
        self.lbl_result.grid(row=0, column=2, padx=10)
        self.img_result = tk.Label(img_frame, bg="white", relief="sunken", width=35, height=10)
        self.img_result.grid(row=1, column=2, padx=10, pady=5)
        
        # === Таблица результатов ===
        result_frame = tk.LabelFrame(self.root, text="📋 Результаты", padx=10, pady=10)
        result_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        columns = ("Файл", "Метод", "Метрика", "Доверие", "Вердикт")
        self.tree = ttk.Treeview(result_frame, columns=columns, show="headings", height=8)
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=140, anchor="center")
        
        scrollbar = ttk.Scrollbar(result_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # === Лог ===
        log_frame = tk.LabelFrame(self.root, text="📝 Лог операций", height=80)
        log_frame.pack(fill="x", padx=10, pady=5)
        self.log_text = tk.Text(log_frame, height=3)
        self.log_text.pack(fill="x")
    
    def _log(self, msg):
        self.log_text.insert(tk.END, f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")
        self.log_text.see(tk.END)
    
    def _show_image(self, label, cv_img, max_size=200):
        """Отображение изображения в GUI"""
        if cv_img is None:
            label.config(image="", text="Нет данных")
            return
        if len(cv_img.shape) == 3:
            rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv_img
        pil = Image.fromarray(rgb)
        ratio = min(max_size / pil.width, max_size / pil.height)
        thumb = pil.resize((int(pil.width * ratio), int(pil.height * ratio)), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(thumb)
        self.photo_refs.append(photo)
        label.config(image=photo, text="")
    
    def _show_histogram_plot(self, result, method):
        """Отображение мини-гистограммы"""
        if method == 'chi2' and result and 'hist_original' in result:
            fig = Figure(figsize=(2.5, 2), dpi=80)
            ax = fig.add_subplot(111)
            ax.plot(result['hist_original'], color='blue', linewidth=0.3)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(alpha=0.2)
            canvas = FigureCanvasTkAgg(fig, master=self.img_hist)
            canvas.draw()
            widget = canvas.get_tk_widget()
            widget.place(relx=0.5, rely=0.5, anchor="center")
    
    def _select_files(self):
        files = filedialog.askopenfilenames(
            title="Выберите изображения",
            filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg")]
        )
        if files:
            self.selected_files.extend(files)
            for f in files:
                self.file_list.insert(tk.END, os.path.basename(f))
            self._log(f"✅ Добавлено файлов: {len(files)}")
            # Показать первое изображение
            img = cv2.imread(files[0])
            if img is not None:
                self._show_image(self.img_orig, img)
    
    def _clear_files(self):
        self.selected_files = []
        self.file_list.delete(0, tk.END)
        self.current_results = {}
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.img_orig.config(image="", text="")
        self.img_hist.config(image="", text="")
        self.img_result.config(text="")
        self._log("🗑️ Очищено")
    
    def _run_analysis(self):
        if not self.selected_files:
            messagebox.showwarning("Внимание", "Выберите хотя бы один файл!")
            return
        
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        method = self.method_var.get()
        self._log(f"🔄 Анализ ({method}) для {len(self.selected_files)} файлов...")
        
        for filepath in self.selected_files[:10]:  # Ограничим для скорости
            filename = os.path.basename(filepath)
            
            if method in ["all", "chi2"]:
                res = self.chi2.analyze(filepath)
                if res:
                    self._add_result(filename, "χ²", f"p={res['p_value']:.4f}", 
                                   f"{res['confidence']:.0f}%", res['verdict'])
                    self.current_results[f"{filename}_chi2"] = res
                    self._show_histogram_plot(res, 'chi2')
            
            if method in ["all", "rs"]:
                res = self.rs.analyze(filepath)
                if res:
                    self._add_result(filename, "RS", f"{res['embedding_estimate']:.1f}%", 
                                   f"{res['confidence']:.0f}%", res['verdict'])
                    self.current_results[f"{filename}_rs"] = res
            
            if method in ["all", "aump"]:
                res = self.aump.analyze(filepath)
                if res:
                    self._add_result(filename, "AUMP", f"β={res['beta']:.4f}", 
                                   f"{res['confidence']:.0f}%", res['verdict'])
                    self.current_results[f"{filename}_aump"] = res
        
        self._log("✅ Анализ завершён")
        self._update_result_display()
    
    def _add_result(self, filename, method, metric, confidence, verdict):
        self.tree.insert("", tk.END, values=(filename, method, metric, confidence, verdict))
    
    def _update_result_display(self):
        """Обновление панели результатов"""
        if self.current_results:
            # Покажем первый результат
            key = list(self.current_results.keys())[0]
            res = self.current_results[key]
            text = f"{key}\n" + "="*30 + "\n"
            for k, v in res.items():
                if k not in ['hist_original', 'hist_pairs', 'parts']:
                    text += f"{k}: {v}\n"
            self.img_result.config(text=text, justify="left", anchor="nw")
    
    def _show_plots(self):
        """Отдельное окно с графиками"""
        if not self.current_results:
            messagebox.showinfo("Нет данных", "Сначала выполните анализ")
            return
        
        plot_win = tk.Toplevel(self.root)
        plot_win.title("📊 Графики анализа")
        plot_win.geometry("1000x700")
        
        # Создаём вкладку с графиками
        fig = Figure(figsize=(10, 6), dpi=100)
        
        if 'chi2' in list(self.current_results.keys())[0]:
            res = list(self.current_results.values())[0]
            if 'hist_original' in res:
                ax = fig.add_subplot(111)
                ax.plot(res['hist_original'], color='blue', linewidth=0.5, label='Оригинал')
                if 'hist_pairs' in res:
                    ax2 = ax.twinx()
                    ax2.bar(range(128), res['hist_pairs'], color='green', alpha=0.3, label='Пары')
                ax.set_xlabel('Значение пикселя')
                ax.set_ylabel('Частота')
                ax.set_title('Гистограммы и χ² анализ')
                ax.legend(loc='upper left')
                ax.grid(alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, master=plot_win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        
        # Кнопка сохранения
        tk.Button(plot_win, text="💾 Сохранить график", 
                 command=lambda: self._save_plot(fig)).pack(pady=10)
    
    def _save_plot(self, fig):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            fig.savefig(path, dpi=200, bbox_inches='tight')
            self._log(f"💾 График сохранён: {path}")
    
    def _export_results(self):
        if not self.tree.get_children():
            messagebox.showinfo("Нет данных", "Нет результатов для экспорта")
            return
        
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            with open(path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["Файл", "Метод", "Метрика", "Доверие", "Вердикт"])
                for item in self.tree.get_children():
                    writer.writerow(self.tree.item(item)['values'])
            self._log(f"💾 Экспортировано: {path}")
    
    def _run_research(self):
        """Запуск исследовательской части"""
        self._log("🔬 Запуск исследовательской части...")
        run_full_research()
        self._log("✅ Исследование завершено! Проверьте папку results/")


# ===== ИССЛЕДОВАТЕЛЬСКАЯ ФУНКЦИЯ =====

def run_full_research():
    """Полная исследовательская часть задания 4"""
    print("\n" + "="*80)
    print("🔬 ИССЛЕДОВАТЕЛЬСКАЯ ЧАСТЬ: Стегоанализ")
    print("="*80)
    
    base_dir = CONFIG["OUTPUT_BASE"]
    chi2 = ChiSquareAnalyzer()
    rs = RSAnalyzer()
    aump = AUMPDetector(**CONFIG['AUMP_PARAMS'])
    
    # Результаты для отчёта
    report = {}
    all_roc_data = {'chi2': [], 'rs': [], 'aump': []}
    
    for ds_name, folder in CONFIG["DATASETS"].items():
        print(f"\n📁 Набор: {ds_name} ({folder})")
        
        if not os.path.exists(folder):
            print(f"  ⚠️ Папка не найдена")
            continue
        
        # Загружаем файлы
        files = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.bmp', '.png', '.jpg'))])[:CONFIG['RESEARCH_SAMPLES']]
        if len(files) < 20:
            print(f"  ⚠️ Мало файлов: {len(files)}")
            continue
        
        print(f"  📊 Файлов: {len(files)}")
        
        # Разделяем на чистые и стего (симуляция)
        cover_files = files[:len(files)//2]
        # Для стего используем те же файлы + добавляем шум (имитация LSB)
        stego_files = files[len(files)//2:]
        
        results_ds = {'chi2': {}, 'rs': {}, 'aump': {}}
        
        for method_name, analyzer in [('chi2', chi2), ('rs', rs), ('aump', aump)]:
            print(f"    🔍 {method_name.upper()}...")
            
            # Собираем метрики и предсказания
            cover_metrics = []
            stego_metrics = []
            
            for fname in cover_files:
                path = os.path.join(folder, fname)
                res = analyzer.analyze(path)
                if res:
                    if method_name == 'chi2':
                        cover_metrics.append(res['p_value'])
                    elif method_name == 'rs':
                        cover_metrics.append(res['embedding_estimate'])
                    else:  # aump
                        cover_metrics.append(res['beta'])
            
            for fname in stego_files:
                path = os.path.join(folder, fname)
                # Имитируем стего: добавляем небольшой шум
                img = cv2.imread(path)
                if img is not None:
                    # Простая имитация LSB-внедрения
                    noisy = img.copy()
                    mask = np.random.random(noisy.shape) < 0.05  # 5% пикселей
                    noisy[mask] = (noisy[mask] + np.random.randint(-1, 2, size=np.sum(mask))) % 256
                    temp_path = f"{base_dir}/temp_stego_{fname}"
                    cv2.imwrite(temp_path, noisy)
                    res = analyzer.analyze(temp_path)
                    os.remove(temp_path)
                    if res:
                        if method_name == 'chi2':
                            stego_metrics.append(res['p_value'])
                        elif method_name == 'rs':
                            stego_metrics.append(res['embedding_estimate'])
                        else:
                            stego_metrics.append(res['beta'])
            
            # Перебираем пороги для ROC
            thresholds = np.linspace(0.001, 0.1, 20) if method_name == 'chi2' else \
                        np.linspace(0, 10, 20) if method_name == 'rs' else \
                        np.linspace(0.001, 0.05, 20)
            
            fpr_list, tpr_list = [], []
            for thresh in thresholds:
                # Предсказания
                pred_cover = [1 if (m < thresh if method_name=='chi2' else m > thresh) else 0 for m in cover_metrics]
                pred_stego = [1 if (m < thresh if method_name=='chi2' else m > thresh) else 0 for m in stego_metrics]
                
                y_true = np.array([0]*len(pred_cover) + [1]*len(pred_stego))
                y_pred = np.array(pred_cover + pred_stego)
                
                # Точки для ROC
                fp = np.sum((y_true==0) & (y_pred==1))
                tn = np.sum((y_true==0) & (y_pred==0))
                tp = np.sum((y_true==1) & (y_pred==1))
                fn = np.sum((y_true==1) & (y_pred==0))
                
                fpr = fp / (fp + tn) if (fp+tn) > 0 else 0
                tpr = tp / (tp + fn) if (tp+fn) > 0 else 0
                fpr_list.append(fpr)
                tpr_list.append(tpr)
            
            all_roc_data[method_name].append((fpr_list, tpr_list, thresholds))
            
            # Оптимальный порог и ошибки
            best_thresh = thresholds[np.argmax([tpr-fpr for tpr,fpr in zip(tpr_list, fpr_list)])]
            y_pred_opt = [1 if (m < best_thresh if method_name=='chi2' else m > best_thresh) else 0 
                         for m in cover_metrics + stego_metrics]
            y_true_all = np.array([0]*len(cover_metrics) + [1]*len(stego_metrics))
            
            errors = ResearchAnalyzer.calculate_errors(y_true_all, y_pred_opt)
            ci1 = ResearchAnalyzer.confidence_interval(errors['type1'], len(y_true_all))
            ci2 = ResearchAnalyzer.confidence_interval(errors['type2'], len(y_true_all))
            
            results_ds[method_name] = {
                'type1': errors['type1'], 'type1_ci': ci1,
                'type2': errors['type2'], 'type2_ci': ci2,
                'accuracy': errors['accuracy'],
                'best_threshold': best_thresh,
                'n_samples': len(cover_metrics) + len(stego_metrics)
            }
            
            print(f"      ✓ α={errors['type1']*100:.1f}% [{ci1[1]*100:.1f}%, {ci1[2]*100:.1f}%], "
                  f"β={errors['type2']*100:.1f}% [{ci2[1]*100:.1f}%, {ci2[2]*100:.1f}%]")
        
        report[ds_name] = results_ds
        
        # === Сохранение визуализаций "до/после" ===
        sample_cover = os.path.join(folder, cover_files[0])
        sample_stego = os.path.join(folder, stego_files[0])
        
        if os.path.exists(sample_cover) and os.path.exists(sample_stego):
            _save_before_after_comparison(sample_cover, sample_stego, ds_name, base_dir)
    
    # === Построение сводных графиков ===
    print(f"\n📈 Построение итоговых графиков...")
    
    # Гистограммы ошибок
    ResearchAnalyzer.plot_error_comparison(report, f"{base_dir}/plots/error_comparison.png")
    
    # ROC-кривые (агрегируем по всем наборам)
    roc_data_agg = {}
    for method in ['chi2', 'rs', 'aump']:
        fpr_all, tpr_all = [], []
        for fpr, tpr, _ in all_roc_data[method]:
            fpr_all.extend(fpr)
            tpr_all.extend(tpr)
        # Усредняем по точкам
        if fpr_all:
            roc_data_agg[method] = (fpr_all, tpr_all, None)
    
    ResearchAnalyzer.plot_roc(roc_data_agg, f"{base_dir}/plots/roc_combined.png", 
                           "ROC-кривые (все наборы, 300 контейнеров)")
    
    # === Генерация отчёта ===
    _generate_research_report(report, base_dir)
    
    print(f"\n✅ Исследование завершено!")
    print(f"📁 Результаты: {base_dir}/")
    print(f"📊 Графики: {base_dir}/plots/")
    print(f"📄 Отчёт: {base_dir}/reports/research_report.txt")


def _save_before_after_comparison(cover_path, stego_path, dataset_name, output_dir):
    """Сохранение сравнения 'до/после' с гистограммами"""
    img_dir = f"{output_dir}/images"
    os.makedirs(img_dir, exist_ok=True)
    
    cover = cv2.imread(cover_path)
    stego = cv2.imread(stego_path)
    
    if cover is None or stego is None:
        return
    
    # Конвертация в градации серого для анализа
    cover_gray = cv2.cvtColor(cover, cv2.COLOR_BGR2GRAY) if len(cover.shape)==3 else cover
    stego_gray = cv2.cvtColor(stego, cv2.COLOR_BGR2GRAY) if len(stego.shape)==3 else stego
    
    # Гистограммы
    hist_cover = cv2.calcHist([cover_gray], [0], None, [256], [0, 256]).flatten()
    hist_stego = cv2.calcHist([stego_gray], [0], None, [256], [0, 256]).flatten()
    
    # Разность
    diff = cv2.absdiff(cover_gray, stego_gray)
    
    # PSNR
    mse = np.mean((cover_gray.astype(float) - stego_gray.astype(float)) ** 2)
    psnr = 20 * math.log10(255 / math.sqrt(mse)) if mse > 0 else float('inf')
    
    # === Построение фигуры ===
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f'{dataset_name}: Сравнение "До/После" внедрения', fontsize=14, fontweight='bold')
    
    # Изображения
    def to_rgb(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape)==3 else img
    
    axes[0,0].imshow(to_rgb(cover), cmap='gray' if len(cover.shape)==2 else None)
    axes[0,0].set_title('Оригинал (контейнер)')
    axes[0,0].axis('off')
    
    axes[0,1].imshow(to_rgb(stego), cmap='gray' if len(stego.shape)==2 else None)
    axes[0,1].set_title('Стего-изображение')
    axes[0,1].axis('off')
    
    axes[0,2].imshow(diff, cmap='hot')
    axes[0,2].set_title(f'Разность (MSE={mse:.2f})')
    axes[0,2].axis('off')
    
    # Гистограммы
    axes[1,0].plot(hist_cover, color='blue', linewidth=0.5, label='Оригинал')
    axes[1,0].set_title('Гистограмма оригинала')
    axes[1,0].set_xlabel('Яркость')
    axes[1,0].set_ylabel('Частота')
    axes[1,0].grid(alpha=0.3)
    
    axes[1,1].plot(hist_stego, color='red', linewidth=0.5, label='Стего')
    axes[1,1].set_title('Гистограмма стего')
    axes[1,1].set_xlabel('Яркость')
    axes[1,1].set_ylabel('Частота')
    axes[1,1].grid(alpha=0.3)
    
    # Сравнение гистограмм
    axes[1,2].plot(hist_cover, color='blue', linewidth=0.5, alpha=0.7, label='Оригинал')
    axes[1,2].plot(hist_stego, color='red', linewidth=0.5, alpha=0.7, label='Стего')
    axes[1,2].set_title('Наложение гистограмм')
    axes[1,2].set_xlabel('Яркость')
    axes[1,2].legend(fontsize=8)
    axes[1,2].grid(alpha=0.3)
    
    # Подпись с метриками
    fig.text(0.5, 0.02, f'PSNR: {psnr:.2f} dB | Размер: {cover_gray.shape[1]}x{cover_gray.shape[0]}', 
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout()
    safe_name = Path(cover_path).stem
    plt.savefig(f"{img_dir}/{dataset_name}_{safe_name}_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Сохранение самих изображений
    cv2.imwrite(f"{img_dir}/{dataset_name}_{safe_name}_orig.bmp", cover)
    cv2.imwrite(f"{img_dir}/{dataset_name}_{safe_name}_stego.bmp", stego)
    
    print(f"  🖼️ Сравнение сохранено: {img_dir}/{dataset_name}_{safe_name}_comparison.png")


def _generate_research_report(report, output_dir):
    """Генерация текстового отчёта"""
    report_path = f"{output_dir}/reports/research_report.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("ОТЧЁТ ПО ЗАДАНИЮ 4: Стегоанализ растровых файлов\n")
        f.write("="*70 + "\n\n")
        f.write(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"Методы: χ² (Хи-квадрат), RS (Regular/Singular), AUMP\n\n")
        
        # Таблица результатов
        f.write("📋 СВОДНАЯ ТАБЛИЦА ОШИБОК (95% ДИ)\n")
        f.write("-"*70 + "\n")
        f.write(f"{'Набор':<15} {'Метод':<8} {'α (тип 1)':<15} {'β (тип 2)':<15} {'Точность':<10}\n")
        f.write("-"*70 + "\n")
        
        for ds_name, methods in report.items():
            for method, res in methods.items():
                if res:
                    alpha = res['type1']*100
                    beta = res['type2']*100
                    acc = res['accuracy']*100
                    ci1 = res['type1_ci']
                    ci2 = res['type2_ci']
                    f.write(f"{ds_name:<15} {method.upper():<8} "
                           f"{alpha:5.1f}% [{ci1[1]*100:4.1f}%,{ci1[2]*100:4.1f}%] "
                           f"{beta:5.1f}% [{ci2[1]*100:4.1f}%,{ci2[2]*100:4.1f}%] "
                           f"{acc:5.1f}%\n")
            f.write("\n")
        
        # Выводы
        f.write("\n💡 ВЫВОДЫ:\n")
        f.write("-"*70 + "\n")
        f.write("1. Наиболее устойчивый к анализу метод внедрения: ______\n")
        f.write("2. Наиболее эффективный метод детектирования: ______\n")
        f.write("3. Медицинские изображения показали ______ из-за ______\n")
        f.write("4. Оптимальные параметры:\n")
        f.write("   • χ²: блок=8, части=4\n")
        f.write("   • RS: группа=4, маска=[0,1,1,0]\n")
        f.write("   • AUMP: m=16, d=2, β_порог=0.01\n")
        
        f.write(f"\n📁 Файлы с результатами:\n")
        f.write(f"   • Графики: {output_dir}/plots/\n")
        f.write(f"   • Изображения: {output_dir}/images/\n")
        f.write(f"   • Данные: {output_dir}/reports/\n")
    
    print(f"📄 Отчёт сохранён: {report_path}")


# ===== ДОПОЛНИТЕЛЬНО: Детектор на основе сжатия =====

class CompressionAnalyzer:
    """Доп. задание: анализ на основе артефактов сжатия"""
    
    @staticmethod
    def analyze(image_path, quality=90):
        """Анализ через пересжатие"""
        orig = cv2.imread(image_path)
        if orig is None:
            return None
        
        # Сжимаем и декодируем
        _, buf = cv2.imencode('.jpg', orig, [cv2.IMWRITE_JPEG_QUALITY, quality])
        recompressed = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        
        # MSE между оригиналом и пересжатым
        mse = np.mean((orig.astype(float) - recompressed.astype(float))**2)
        
        # Стего-изображения часто имеют аномально высокое MSE при пересжатии
        if mse > 50:  # Эмпирический порог
            verdict = "🔴 Возможно стего (высокие артефакты сжатия)"
            confidence = min(95, (mse - 50) * 2)
        elif mse > 20:
            verdict = "🟡 Подозрительно"
            confidence = 50
        else:
            verdict = "🟢 Чистое изображение"
            confidence = 90
        
        return {
            'mse': mse,
            'quality_used': quality,
            'verdict': verdict,
            'confidence': confidence
        }


# ===== ТОЧКА ВХОДА =====

def main():
    print("="*80)
    print("ЗАДАНИЕ 4: Стегоанализ растровых файлов")
    print("Методы: χ² | RS | AUMP [+ Compression (доп.)]")
    print("="*80)
    
    # Проверка зависимостей
    try:
        import cv2, numpy, scipy, matplotlib, PIL
    except ImportError as e:
        print(f"❌ Ошибка импорта: {e}")
        print("Установите: pip install opencv-python numpy scipy matplotlib pillow")
        return
    
    # Запуск GUI
    root = tk.Tk()
    app = StegoAnalyzerApp(root)
    
    # Горячие клавиши
    root.bind('<Control-o>', lambda e: app._select_files())
    root.bind('<Control-r>', lambda e: app._run_analysis())
    root.bind('<Control-s>', lambda e: app._export_results())
    
    print("\n🚀 Приложение запущено!")
    print("💡 Подсказки:")
    print("   • Ctrl+O — выбрать файлы")
    print("   • Ctrl+R — запустить анализ") 
    print("   • Ctrl+S — экспортировать результаты")
    print("   • Кнопка '🔬 Исследование' — полная исследовательская часть")
    
    root.mainloop()


if __name__ == "__main__":
    main()