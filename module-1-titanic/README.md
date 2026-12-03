# 🚢 Module 1 — Titanic: EDA + бинарная классификация

**Автор:** Стрельцова Виктория Игоревна, АСОиУбз-23-1 (ЗФО)  
**Дата:** 2026-12-03

## 📊 Результаты

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|--------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.8045 | 0.7833 | 0.6812 | 0.7287 | 0.8486 |
| Decision Tree | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8132 |

**Лучшая модель:** Logistic Regression (ROC-AUC = 0.8486).

**Время обучения:** 0.01 сек (LR), 0.01 сек (DT).

## 🚀 Быстрый старт

Для загрузки сохранённой модели и необходимых трансформеров:

```python
import joblib
import json
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Cutekiwi-kiwi/ml-course-Streltsova/main/module-1-titanic"

# Загрузка Logistic Regression
model = joblib.load(
    BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content)
)

# Загрузка масштабировщика
scaler = joblib.load(
    BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content)
)

# Загрузка кодировщика пола
le_sex = joblib.load(
    BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl").content)
)

# Загрузка списка признаков
feature_cols = requests.get(
    f"{BASE_URL}/models/feature_cols.json"
).json()

print("Модель и трансформеры успешно загружены!")
```

## 📁 Структура проекта

- `data/` — исходные данные Titanic и описание датасета.
- `models/` — обученные модели, трансформеры, список признаков и метрики.
- `notebook.ipynb` — полный ход выполнения практической работы.

## 📝 Описание

В рамках модуля выполнены:
- Исследовательский анализ данных (EDA).
- Обработка пропущенных значений.
- Создание новых признаков (Feature Engineering).
- Кодирование категориальных признаков.
- Обучение Logistic Regression и Decision Tree.
- Оценка качества и интерпретация моделей.
- Создание функции для предсказания выживания нового пассажира.
- Сохранение обученных моделей и трансформеров.