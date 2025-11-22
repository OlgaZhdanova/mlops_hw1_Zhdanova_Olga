**MLOps Homework 1 — Жданова Ольга**

*Цель проекта:* показать базовый MLOps-пайплайн с использованием DVC и MLflow. Проект включает подготовку данных, обучение модели (Logistic Regression или Random Forest) и логирование экспериментов

*Как запустить?*

1. Клонируйте репозиторий git clone https://github.com/OlgaZhdanova/mlops_hw1_Zhdanova_Olga.git
cd mlops_hw1_Zhdanova_Olga
2. Установите зависимости pip install -r requirements.txt
3. Загрузите данные через dvc dvc pull
4. Запустите пайплайн dvc repro

*Описание пайплайна*

Проект состоит из двух стадий DVC:
1. prepare — подготовка данных:
- Сплит данных на train/test
- Базовая очистка
- Сохранение в data/processed/
2. train — обучение модели:
- Обучение Logistic Regression или Random Forest
- Логирование параметров и метрик в MLflow
- Сохранение модели как model.pkl
  
Все зависимости, артефакты и результаты версионируются через DVC.

*Для просмтора результатов* mlflow ui --backend-store-uri sqlite:///mlflow.db

После запуска UI доступен по этому адресу http://127.0.0.1:5000
