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

Выполните ячейки сверху вниз. Обучение и метрики находятся в [01_training.ipynb](notebooks/01_training.ipynb), сохранение и проверка Pipeline — в [02_pipeline.ipynb](notebooks/02_pipeline.ipynb).

## Структура проекта

- `airbnb_mlops/` — чтение S3, подготовка данных, обучение и API.
- `docker/` и `compose.yaml` — сборка и совместный запуск двух сервисов.
