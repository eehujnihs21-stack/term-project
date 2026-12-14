# AI 텀프로젝트 통합 대시보드

FastAPI 백엔드와 Streamlit 프론트엔드를 연동한 통합 AI·데이터 분석 프로젝트입니다.

## 주요 기능 및 실행 화면

### 1. FastAPI Swagger 문서 (`/docs`)
주요 API 엔드포인트(`/health`, `/webhook/comment`, `/api/comments`, `/api/ml/*`, `/api/vision/*`, `/api/rag/*`)를 제공합니다.
![FastAPI Swagger](./images/api.png)

### 2. 댓글 웹훅 (자동 응답 생성)
작성자와 댓글 내용을 입력하면 안내 답변을 생성해 보여줍니다.
![댓글 웹훅](./images/image1.png)

### 3. Titanic ML (생존 예측)
선실 등급, 성별, 나이 값을 입력해 생존 예측 결과와 확률을 출력합니다.
![Titanic ML](./images/image2.png)

### 4. Vision (객체 탐지 / 분류)
업로드한 이미지에서 객체를 탐지하고 결과를 시각화합니다.
![Vision](./images/image3.png)

### 5. RAG 문서 Q&A
문서(`.txt`, `.pdf`)를 업로드한 뒤 질문하면 관련 내용을 바탕으로 답변합니다.
![RAG 문서 Q&A](./images/image4.png)
