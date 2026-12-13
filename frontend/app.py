import base64
import os
import time
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="통합 AI·데이터 분석 웹 앱", layout="wide")

default_api = os.environ.get("API_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
with st.sidebar:
    st.header("연결 설정")
    api_base = st.text_input("Backend API URL", value=default_api).rstrip("/")
    st.caption("외부 FastAPI 서버가 있으면 해당 URL을 입력하세요.")

st.title("통합 AI·데이터 분석 웹 서비스")
st.caption(f"Backend API: {api_base or '(미설정)'}")


def backend_reachable() -> bool:
    if not api_base:
        return False
    try:
        r = requests.get(f"{api_base}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


is_backend_up = backend_reachable()
if not is_backend_up:
    st.info(
        "현재 FastAPI 백엔드 서버에 연결되지 않았습니다. "
        "로컬에서 `uvicorn backend.main:app --host 0.0.0.0 --port 8001`을 실행하거나 "
        "사이드바에 배포된 백엔드 URL을 입력해 주세요."
    )

tab1, tab2, tab3, tab4 = st.tabs([
    "1. 댓글 웹훅 & Gemini",
    "2. Titanic ML (6모델 비교)",
    "3. Vision (ResNet-18 / YOLOv8)",
    "4. RAG 문서 Q&A (LangChain)",
])

with tab1:
    st.subheader("댓글 웹훅 수신 및 AI 자동 답변")
    col1, col2 = st.columns(2)
    with col1:
        post_id = st.text_input("게시글 ID", "post_01")
        author = st.text_input("작성자", "방문자")
    with col2:
        content = st.text_input("댓글/문의 내용", "발표 일정과 제출 방법을 알려주세요.")

    if st.button("웹훅 전송 및 답변 생성", type="primary", disabled=not is_backend_up):
        cid = f"cmt_{int(time.time() * 1000)}"
        try:
            r = requests.post(
                f"{api_base}/webhook/comment",
                json={"comment_id": cid, "post_id": post_id, "author": author, "content": content},
                timeout=15,
            )
            st.write("접수 응답:", r.status_code, r.json())
            time.sleep(3)
        except Exception as e:
            st.error(f"요청 실패: {e}")

    st.button("댓글 목록 새로고침", disabled=not is_backend_up)

    if is_backend_up:
        try:
            items = requests.get(f"{api_base}/api/comments", timeout=15).json().get("items", [])
            for it in items:
                st.markdown(f"**[{it['status']}] {it['author']}**: {it['content']}")
                if it.get("reply"):
                    st.info(f"AI 답변: {it['reply']}")
        except Exception as e:
            st.warning(f"댓글 목록 조회 실패: {e}")

with tab2:
    st.subheader("Titanic 데이터 6개 모델 비교 및 생존 예측")
    if st.button("6개 모델 성과지표 불러오기", type="primary", disabled=not is_backend_up):
        try:
            res = requests.get(f"{api_base}/api/ml/evaluate", timeout=120).json()
            data = res.get("data") or {}
            st.write("EDA 요약:", data.get("eda"))
            comp = data.get("model_comparison") or []
            if comp:
                st.dataframe(pd.DataFrame(comp), use_container_width=True)
            st.success(f"최종 선정 모델: {data.get('selected_model')}")
            st.write("test.csv vs genderclassmodel.csv 성과지표:", data.get("test_evaluation"))
        except Exception as e:
            st.error(f"평가 조회 실패: {e}")

    st.divider()
    st.markdown("**단일 승객 생존 예측**")
    c1, c2, c3 = st.columns(3)
    with c1:
        pclass = st.selectbox("선실 등급 (Pclass)", [1, 2, 3])
        sex = st.selectbox("성별 (Sex)", ["female", "male"])
    with c2:
        age = st.number_input("나이 (Age)", min_value=0.0, max_value=100.0, value=25.0)
        fare = st.number_input("요금 (Fare)", min_value=0.0, max_value=600.0, value=32.0)
    with c3:
        sibsp = st.number_input("형제/배우자 (SibSp)", min_value=0, max_value=10, value=0)
        parch = st.number_input("부모/자녀 (Parch)", min_value=0, max_value=10, value=0)

    if st.button("생존 예측 실행", disabled=not is_backend_up):
        try:
            pred = requests.post(
                f"{api_base}/api/ml/predict",
                json={"Pclass": pclass, "Sex": sex, "Age": age, "Fare": fare, "SibSp": sibsp, "Parch": parch},
                timeout=60,
            ).json()
            st.json(pred.get("data"))
        except Exception as e:
            st.error(f"예측 실패: {e}")

with tab3:
    st.subheader("ResNet-18 이미지 분류 & YOLOv8 객체 탐지")
    up_img = st.file_uploader("검증 이미지 업로드", type=["png", "jpg", "jpeg", "webp"])
    img_url = st.text_input("또는 이미지 URL 입력 (ResNet-18 분류용)", "")

    if up_img is not None:
        raw_img = up_img.getvalue()
        st.image(raw_img, caption=up_img.name, width=320)

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("ResNet-18 분류 실행", type="primary", disabled=not is_backend_up):
                try:
                    r = requests.post(
                        f"{api_base}/api/vision/classify",
                        files={"file": (up_img.name, raw_img, up_img.type or "image/jpeg")},
                        timeout=60,
                    ).json()
                    st.json(r.get("data"))
                except Exception as e:
                    st.error(f"분류 실패: {e}")
        with col_b:
            if st.button("YOLOv8 객체 탐지 실행", disabled=not is_backend_up):
                try:
                    r = requests.post(
                        f"{api_base}/api/vision/detect",
                        files={"file": (up_img.name, raw_img, up_img.type or "image/jpeg")},
                        timeout=60,
                    ).json()
                    d = r.get("data") or {}
                    st.write(f"탐지 객체 수: {d.get('count')}")
                    st.json(d.get("detections"))
                    if d.get("annotated_b64"):
                        st.image(base64.b64decode(d["annotated_b64"]), caption="YOLOv8 탐지 결과")
                except Exception as e:
                    st.error(f"탐지 실패: {e}")
    elif img_url.strip() and st.button("URL로 ResNet-18 분류", disabled=not is_backend_up):
        try:
            r = requests.post(f"{api_base}/api/vision/classify", data={"image_url": img_url.strip()}, timeout=60).json()
            st.json(r.get("data"))
        except Exception as e:
            st.error(f"분류 실패: {e}")

with tab4:
    st.subheader("LangChain + FAISS 기반 RAG 문서 Q&A")
    up_doc = st.file_uploader("문서 업로드 (.txt, .pdf)", type=["txt", "pdf"])
    if up_doc is not None and st.button("문서 인덱싱", type="primary", disabled=not is_backend_up):
        try:
            r = requests.post(
                f"{api_base}/api/rag/upload",
                files={"file": (up_doc.name, up_doc.getvalue())},
                timeout=60,
            ).json()
            st.json(r.get("data"))
        except Exception as e:
            st.error(f"업로드 실패: {e}")

    question = st.text_input("문서 내용에 대해 질문하기", "주요 기능과 제출 요건은 무엇인가요?")
    top_k = st.slider("검색 청크 수 (top_k)", 1, 6, 3)
    if st.button("질문하기", disabled=not is_backend_up):
        try:
            r = requests.post(
                f"{api_base}/api/rag/ask",
                json={"question": question, "top_k": top_k},
                timeout=60,
            ).json()
            d = r.get("data") or {}
            st.markdown("### 답변")
            st.write(d.get("answer"))
            with st.expander("참고 청크 보기"):
                st.json(d.get("sources"))
        except Exception as e:
            st.error(f"질문 실패: {e}")
