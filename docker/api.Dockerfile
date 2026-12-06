FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-model.txt requirements-api.txt ./
RUN python -m pip install --no-cache-dir -r requirements-api.txt
COPY airbnb_mlops/__init__.py airbnb_mlops/features.py airbnb_mlops/artifacts.py airbnb_mlops/api.py ./airbnb_mlops/

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "airbnb_mlops.api:app", "--host", "0.0.0.0", "--port", "8000"]
