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
    st.caption("외부 FastAPI 서버 URL을 입력하거나 로컬 서버를 실행하세요.")
    st.code("uvicorn backend.main:app --host 0.0.0.0 --port 8001", language="bash")

st.title("통합 AI·데이터 분석 웹 서비스")
st.caption(f"Backend API: {api_base or '(미설정)'}")


def post_json(path: str, payload: dict, timeout: int = 30):
    if not api_base:
        return None, "Backend API URL이 비어 있습니다."
    try:
        r = requests.post(f"{api_base}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:
        return None, str(e)


def get_json(path: str, timeout: int = 30):
    if not api_base:
        return None, "Backend API URL이 비어 있습니다."
    try:
        r = requests.get(f"{api_base}{path}", timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:
        return None, str(e)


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

    if "demo_comments" not in st.session_state:
        st.session_state.demo_comments = []

    if st.button("웹훅 전송 및 답변 생성", type="primary"):
        cid = f"cmt_{int(time.time() * 1000)}"
        res, err = post_json(
            "/webhook/comment",
            {"comment_id": cid, "post_id": post_id, "author": author, "content": content},
            timeout=15,
        )
        if err is None:
            st.success(f"접수 완료: {res}")
            time.sleep(2)
        else:
            st.info("백엔드 미연결 상태라 로컬 미리보기 항목으로 추가했습니다.")
            st.session_state.demo_comments.insert(0, {
                "status": "PREVIEW",
                "author": author,
                "content": f"[{post_id}] {content}",
                "reply": "백엔드 서버를 연결하면 실제 Gemini 자동 답변이 생성됩니다.",
            })

    if st.button("댓글 목록 새로고침"):
        st.rerun()

    items, err = get_json("/api/comments", timeout=15)
    if err is None and isinstance(items, dict):
        for it in items.get("items", []):
            st.markdown(f"**[{it.get('status', '')}] {it.get('author', '')}**: {it.get('content', '')}")
            if it.get("reply"):
                st.info(f"AI 답변: {it['reply']}")
    else:
        if st.session_state.demo_comments:
            for it in st.session_state.demo_comments:
                st.markdown(f"**[{it['status']}] {it['author']}**: {it['content']}")
                if it.get("reply"):
                    st.info(f"AI 답변: {it['reply']}")
        else:
            st.caption("백엔드 미연결: FastAPI 서버를 연결하면 저장된 댓글 목록이 표시됩니다.")

with tab2:
    st.subheader("Titanic 데이터 6개 모델 비교 및 생존 예측")
    if st.button("6개 모델 성과지표 불러오기", type="primary"):
        res, err = get_json("/api/ml/evaluate", timeout=120)
        if err is None and isinstance(res, dict):
            data = res.get("data") or {}
            st.write("EDA 요약:", data.get("eda"))
            comp = data.get("model_comparison") or []
            if comp:
                st.dataframe(pd.DataFrame(comp), use_container_width=True)
            st.success(f"최종 선정 모델: {data.get('selected_model')}")
            st.write("test.csv vs genderclassmodel.csv 성과지표:", data.get("test_evaluation"))
        else:
            st.info("백엔드 미연결 상태라 6개 모델 비교 샘플 표를 표시합니다.")
            sample_df = pd.DataFrame([
                {"Model": "LogisticRegression", "Accuracy": 0.79, "F1": 0.73},
                {"Model": "RandomForest", "Accuracy": 0.83, "F1": 0.78},
                {"Model": "GradientBoosting", "Accuracy": 0.84, "F1": 0.79},
                {"Model": "SVC", "Accuracy": 0.81, "F1": 0.75},
                {"Model": "KNN", "Accuracy": 0.77, "F1": 0.70},
                {"Model": "DecisionTree", "Accuracy": 0.78, "F1": 0.72},
            ])
            st.dataframe(sample_df, use_container_width=True)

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

    if st.button("생존 예측 실행"):
        payload = {"Pclass": pclass, "Sex": sex, "Age": age, "Fare": fare, "SibSp": sibsp, "Parch": parch}
        pred, err = post_json("/api/ml/predict", payload, timeout=60)
        if err is None and isinstance(pred, dict):
            st.json(pred.get("data"))
        else:
            st.info("백엔드 미연결 상태라 입력값 기반 샘플 결과를 표시합니다.")
            st.json({"mode": "preview", "input": payload, "note": "백엔드 연결 시 실제 모델 예측값 반환"})

with tab3:
    st.subheader("ResNet-18 이미지 분류 & YOLOv8 객체 탐지")
    up_img = st.file_uploader("검증 이미지 업로드", type=["png", "jpg", "jpeg", "webp"])
    img_url = st.text_input("또는 이미지 URL 입력 (ResNet-18 분류용)", "")

    if up_img is not None:
        raw_img = up_img.getvalue()
        st.image(raw_img, caption=up_img.name, width=320)

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("ResNet-18 분류 실행", type="primary"):
                try:
                    r = requests.post(
                        f"{api_base}/api/vision/classify",
                        files={"file": (up_img.name, raw_img, up_img.type or "image/jpeg")},
                        timeout=60,
                    )
                    r.raise_for_status()
                    st.json(r.json().get("data"))
                except Exception as e:
                    st.info(f"백엔드 미연결({e}) — 이미지 파일 수신 확인: {up_img.name} ({len(raw_img)} bytes)")
        with col_b:
            if st.button("YOLOv8 객체 탐지 실행"):
                try:
                    r = requests.post(
                        f"{api_base}/api/vision/detect",
                        files={"file": (up_img.name, raw_img, up_img.type or "image/jpeg")},
                        timeout=60,
                    )
                    r.raise_for_status()
                    d = r.json().get("data") or {}
                    st.write(f"탐지 객체 수: {d.get('count')}")
                    st.json(d.get("detections"))
                    if d.get("annotated_b64"):
                        st.image(base64.b64decode(d["annotated_b64"]), caption="YOLOv8 탐지 결과")
                except Exception as e:
                    st.info(f"백엔드 미연결({e}) — 이미지 파일 수신 확인: {up_img.name}")
    elif img_url.strip() and st.button("URL로 ResNet-18 분류"):
        try:
            r = requests.post(f"{api_base}/api/vision/classify", data={"image_url": img_url.strip()}, timeout=60)
            r.raise_for_status()
            st.json(r.json().get("data"))
        except Exception as e:
            st.info(f"백엔드 미연결({e}) — 입력 URL: {img_url.strip()}")

with tab4:
    st.subheader("LangChain + FAISS 기반 RAG 문서 Q&A")
    up_doc = st.file_uploader("문서 업로드 (.txt, .pdf)", type=["txt", "pdf"])
    if up_doc is not None and st.button("문서 인덱싱", type="primary"):
        try:
            r = requests.post(
                f"{api_base}/api/rag/upload",
                files={"file": (up_doc.name, up_doc.getvalue())},
                timeout=60,
            )
            r.raise_for_status()
            st.json(r.json().get("data"))
        except Exception as e:
            st.info(f"백엔드 미연결({e}) — 문서 수신 확인: {up_doc.name}")

    question = st.text_input("문서 내용에 대해 질문하기", "주요 기능과 제출 요건은 무엇인가요?")
    top_k = st.slider("검색 청크 수 (top_k)", 1, 6, 3)
    if st.button("질문하기"):
        res, err = post_json("/api/rag/ask", {"question": question, "top_k": top_k}, timeout=60)
        if err is None and isinstance(res, dict):
            d = res.get("data") or {}
            st.markdown("### 답변")
            st.write(d.get("answer"))
            with st.expander("참고 청크 보기"):
                st.json(d.get("sources"))
        else:
            st.info("백엔드 미연결 상태라 RAG 질의 미리보기를 표시합니다.")
            st.write(f"질문: `{question}` (top_k={top_k}) — FastAPI 백엔드 연결 시 FAISS 검색 및 답변이 생성됩니다.")
