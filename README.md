# Прогноз цены аренды в Лондоне

ДЗ1 по ML/DLOps. Модель предсказывает цену за ночь по характеристикам объявления Inside Airbnb London. Учебный CSV загружается из `s3://mlops26-course-bucket/prepared/train.csv` через `boto3`.

## Настройка S3

Выполните в PowerShell из корня проекта:

```powershell
Copy-Item .env.example .env
```

В `.env` раскомментируйте `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` и укажите ключи курса. Адрес S3 и путь к CSV уже заданы в шаблоне. Файл `.env` с ключами храните локально.

## Запуск в Docker

Запустите Docker Desktop и выполните:

```powershell
docker compose up --build -d --wait
docker compose ps -a
```

Сервис `train` сохраняет обученный Pipeline в общий том как `model.pkl` и завершается с кодом `0`. Сервис `api` загружает модель из тома и переходит в состояние `healthy`.

Проверьте прогноз:

```powershell
curl.exe http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@request.json"
```

Ответ содержит поле `predicted_price`. Чтобы остановить сервисы, выполните `docker compose down`.

## Ноутбуки

Для запуска используйте Python 3.13 и тот же `.env`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Выполните ячейки сверху вниз. Обучение и метрики находятся в [01_training.ipynb](notebooks/01_training.ipynb), сохранение и проверка Pipeline - в [02_pipeline.ipynb](notebooks/02_pipeline.ipynb).

## Структура проекта

- `airbnb_mlops/` - чтение S3, подготовка данных, обучение и API.
- `docker/` и `compose.yaml` - сборка и совместный запуск двух сервисов.

## ДЗ2

### Эксперименты MLflow

Установите зависимости в то же окружение Python 3.13. Ноутбук использует доступ к S3 из `.env` и читает `prepared/listings.csv` из учебного бакета.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -r requirements-mlflow.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Запустите ноутбук сверху вниз. Оба варианта обучаются на снимке от 21 марта 2026 года. Настройки сравниваются на снимке от 19 июня, итоговые метрики считаются на снимке от 17 сентября. Ноутбук показывает таблицу сравнения и проверяет прогнозы после восстановления выбранной модели. База SQLite и модели сохраняются локально в `artifacts/mlflow/`.

[Ноутбук MLflow](notebooks/03_mlflow.ipynb)

### Тесты и CI

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-tests.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Тесты проверяют чтение и подготовку данных, предобработку, сохранение Pipeline и `POST /predict`. Для них достаточно небольших синтетических данных. GitHub Actions запускает те же тесты при `push` и `pull_request`.

[Workflow](.github/workflows/tests.yml)

### Дашборд Streamlit

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Загрузите базовый и новый CSV с колонкой `predicted_price`. Дашборд показывает количество объявлений, среднее, медиану, 95-й процентиль и сравнивает распределения на двух графиках. При первом открытии показан синтетический пример.

[Базовая выборка](examples/baseline_predictions.csv)

[Новая выборка](examples/new_predictions.csv)
