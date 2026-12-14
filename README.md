# AI 텀프로젝트 통합 대시보드

FastAPI 백엔드와 Streamlit 프론트엔드를 연동한 통합 AI·데이터 분석 프로젝트입니다.

## Docker 이미지 다운로드
- 파일명: `term-project.tar` (약 1.91GB)
- 다운로드 링크: `https://drive.google.com/여기에_구글드라이브_공유_링크_붙여넣기`
- 실행 예시:
  ```bash
  docker load -i term-project.tar
  ```

## 폴더 구조

```text
term-project/
├── backend/
├── frontend/
├── images/
│   ├── api.png
│   ├── image1.png
│   ├── image2.png
│   ├── image3.png
│   └── image4.png
├── Dockerfile
├── README.md
└── requirements.txt
```

## 주요 기능 및 실행 화면

### 1. FastAPI Swagger 문서 (`/docs`)
주요 API 엔드포인트(`/health`, `/webhook/comment`, `/api/comments`, `/api/ml/*`, `/api/vision/*`, `/api/rag/*`)를 제공합니다.

<img src="./images/api.png" alt="FastAPI Swagger" width="600">

### 2. 댓글 웹훅 (자동 응답 생성)
작성자와 댓글 내용을 입력하면 안내 답변을 생성해 보여줍니다.

<img src="./images/image1.png" alt="댓글 웹훅" width="600">

### 3. Titanic ML (생존 예측)
선실 등급, 성별, 나이 값을 입력해 생존 예측 결과와 확률을 출력합니다.

<img src="./images/image2.png" alt="Titanic ML" width="600">

### 4. Vision (객체 탐지 / 분류)
업로드한 이미지에서 객체를 탐지하고 결과를 시각화합니다.

<img src="./images/image3.png" alt="Vision" width="600">

### 5. RAG 문서 Q&A
문서(`.txt`, `.pdf`)를 업로드한 뒤 질문하면 관련 내용을 바탕으로 답변합니다.

<img src="./images/image4.png" alt="RAG 문서 Q&A" width="600">
