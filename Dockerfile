FROM python:3.14-slim

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -c "import os, urllib.request; os.makedirs('models', exist_ok=True); urllib.request.urlretrieve('https://github.com/haticeikrakalkan/eurosat-api/releases/download/v1/resnet18_eurosat_v2.pth', 'models/resnet18_eurosat_v2.pth')"

EXPOSE 8000

CMD exec python -m uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}