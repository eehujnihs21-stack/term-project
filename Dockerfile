FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# OpenCV, PyTorch/이미지 처리 및 기본 빌드에 필요한 시스템 패키지 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 파이썬 의존성 설치
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# 프로젝트 소스 복사
COPY . .

# FastAPI(8001), Streamlit(8502) 포트 노출
EXPOSE 8001 8502

# 백엔드(FastAPI)와 프론트엔드(Streamlit) 실행
CMD ["sh", "-c", "python -m uvicorn backend.main:app --host 0.0.0.0 --port 8001 & python -m streamlit run frontend/app.py --server.port 8502 --server.address 0.0.0.0"]





