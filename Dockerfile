FROM python:3.11-slim

WORKDIR /app

# 이미지/영상/시스템 의존성 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8001 8501

# FastAPI(8001)와 Streamlit(8501)을 함께 실행
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port 8001 & streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"]