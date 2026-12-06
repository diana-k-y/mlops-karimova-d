FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-model.txt requirements-train.txt ./
RUN python -m pip install --no-cache-dir -r requirements-train.txt
COPY airbnb_mlops/__init__.py airbnb_mlops/data.py airbnb_mlops/features.py airbnb_mlops/model.py airbnb_mlops/artifacts.py airbnb_mlops/train.py ./airbnb_mlops/

CMD ["python", "-m", "airbnb_mlops.train"]
