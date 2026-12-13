import base64
import io
import os
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, List, Optional

import requests
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from backend.ml_titanic import evaluate_titanic_suite, predict_single_passenger

PORT = int(os.environ.get("API_PORT", "8001"))


class CommentWebhookIn(BaseModel):
    comment_id: str = Field(..., min_length=1)
    post_id: str = Field(..., min_length=1)
    author: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class TitanicPredictIn(BaseModel):
    Pclass: int = Field(..., ge=1, le=3)
    Sex: str = Field(default="female")
    Age: Optional[float] = Field(default=25.0, ge=0, le=100)
    SibSp: int = Field(default=0, ge=0, le=10)
    Parch: int = Field(default=0, ge=0, le=10)
    Fare: Optional[float] = Field(default=32.0, ge=0)
    Embarked: str = Field(default="S")


class RagAskIn(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class ApiResponse(BaseModel):
    ok: bool = True
    data: Optional[Dict[str, Any]] = None
    items: Optional[List[Any]] = None
    message: Optional[str] = None


COMMENTS_DB: Dict[str, Dict[str, Any]] = {}
SETTINGS_DB: Dict[str, Any] = {"auto_reply_enabled": True, "tone": "친절하고 명확한 말투"}

RAG_STATE: Dict[str, Any] = {
    "vectorstore": None,
    "doc_count": 0,
    "chunk_count": 0,
    "raw_texts": [],
}

TITANIC_CACHE: Dict[str, Any] = {"bundle": None}


@lru_cache(maxsize=1)
def get_resnet18():
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights).to(device)
    model.eval()
    return model, weights.transforms(), weights.meta["categories"], device


@lru_cache(maxsize=1)
def get_yolo8():
    from ultralytics import YOLO

    return YOLO("yolov8n.pt")


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def get_titanic_bundle() -> Dict[str, Any]:
    if TITANIC_CACHE["bundle"] is None:
        TITANIC_CACHE["bundle"] = evaluate_titanic_suite()
    return TITANIC_CACHE["bundle"]


def call_gemini(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "GEMINI_API_KEY가 설정되지 않아 테스트 응답으로 대체합니다."

    from google import genai

    client = genai.Client(api_key=api_key)
    for model_name in ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.0-flash-lite"]:
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                return text
        except Exception:
            continue
    return "사용 가능한 Gemini 모델을 찾지 못했습니다."


app = FastAPI(title="Integrated AI & Data Analytics API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _process_comment(comment_id: str) -> None:
    rec = COMMENTS_DB.get(comment_id)
    if not rec:
        return
    rec["status"] = "processing"
    rec["updated_at"] = _now()
    try:
        if SETTINGS_DB.get("auto_reply_enabled", True):
            prompt = (
                f"말투: {SETTINGS_DB.get('tone', '친절하고 명확한 말투')}\n"
                f"다음 댓글에 간결하고 자연스럽게 답변해 주세요.\n"
                f"댓글: {rec['content']}"
            )
            rec["reply"] = call_gemini(prompt)
        else:
            rec["reply"] = "자동 답변 비활성화 상태입니다."
        rec["status"] = "completed"
        rec["error"] = None
    except Exception as exc:
        rec["status"] = "failed"
        rec["error"] = str(exc)
    finally:
        rec["updated_at"] = _now()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "port": PORT,
        "comments": len(COMMENTS_DB),
        "rag_chunks": RAG_STATE["chunk_count"],
    }


@app.post("/webhook/comment", status_code=202)
def webhook_comment(payload: CommentWebhookIn, background_tasks: BackgroundTasks):
    if payload.comment_id in COMMENTS_DB:
        raise HTTPException(status_code=409, detail="중복 comment_id")
    now = _now()
    COMMENTS_DB[payload.comment_id] = {
        "comment_id": payload.comment_id,
        "post_id": payload.post_id,
        "author": payload.author,
        "content": payload.content,
        "status": "pending",
        "reply": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    background_tasks.add_task(_process_comment, payload.comment_id)
    return {"ok": True, "comment_id": payload.comment_id, "status": "pending"}


@app.get("/api/comments")
def list_comments():
    return ApiResponse(ok=True, items=list(reversed(list(COMMENTS_DB.values()))))


@app.get("/api/ml/evaluate")
def ml_evaluate():
    bundle = get_titanic_bundle()
    return ApiResponse(
        ok=True,
        data={
            "eda": bundle["eda"],
            "model_comparison": bundle["model_comparison"],
            "selected_model": bundle["selected_model"],
            "test_evaluation": bundle["test_evaluation"],
        },
    )


@app.post("/api/ml/predict")
def ml_predict(payload: TitanicPredictIn):
    bundle = get_titanic_bundle()
    pred, prob = predict_single_passenger(bundle["_best_pipeline"], payload.model_dump())
    return ApiResponse(
        ok=True,
        data={
            "model_used": bundle["selected_model"],
            "survived_prediction": pred,
            "survival_probability": prob,
        },
    )


@app.post("/api/vision/classify")
def vision_classify(file: UploadFile = File(default=None), image_url: str = Form(default=None)):
    import torch

    if file is not None:
        raw = file.file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="빈 파일")
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    elif image_url and image_url.strip():
        resp = requests.get(image_url.strip(), timeout=15)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    else:
        raise HTTPException(status_code=400, detail="파일 또는 image_url이 필요합니다.")

    model, preprocess, categories, device = get_resnet18()
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        top_p, top_i = torch.topk(probs, k=3)

    return ApiResponse(
        ok=True,
        data={
            "top_label": categories[int(top_i[0])],
            "probability_pct": round(float(top_p[0]) * 100, 2),
            "top3": [
                {"label": categories[int(i)], "pct": round(float(p) * 100, 2)}
                for p, i in zip(top_p, top_i)
            ],
        },
    )


@app.post("/api/vision/detect")
def vision_detect(file: UploadFile = File(...)):
    raw = file.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="빈 파일")
    img = Image.open(io.BytesIO(raw)).convert("RGB")

    res = get_yolo8()(img, verbose=False)[0]
    dets: List[Dict[str, Any]] = []
    draw = ImageDraw.Draw(img)

    for box in (res.boxes or []):
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        label = (res.names or {}).get(cls_id, str(cls_id))
        dets.append(
            {
                "label": label,
                "conf_pct": round(conf * 100, 2),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )
        draw.rectangle([x1, y1, x2, y2], outline="#00FF88", width=3)
        draw.text((x1 + 4, max(0.0, y1 - 14)), f"{label} {conf:.2f}", fill="#00FF88")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return ApiResponse(
        ok=True,
        data={
            "count": len(dets),
            "detections": dets,
            "annotated_b64": base64.b64encode(buf.getvalue()).decode("utf-8"),
        },
    )


@app.post("/api/rag/upload")
def rag_upload(file: UploadFile = File(...)):
    raw = file.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="빈 파일")

    filename = file.filename or "document.txt"
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(raw)).pages)
    else:
        text = raw.decode("utf-8", errors="ignore")

    cleaned = " ".join(text.split())
    if not cleaned:
        raise HTTPException(status_code=400, detail="문서에서 텍스트를 추출하지 못했습니다.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    docs = splitter.create_documents([cleaned], metadatas=[{"source": filename}])

    emb = get_embeddings()
    if RAG_STATE["vectorstore"] is None:
        RAG_STATE["vectorstore"] = FAISS.from_documents(docs, emb)
    else:
        RAG_STATE["vectorstore"].add_documents(docs)

    RAG_STATE["doc_count"] += 1
    RAG_STATE["chunk_count"] += len(docs)
    RAG_STATE["raw_texts"].extend([d.page_content for d in docs])

    return ApiResponse(
        ok=True,
        data={
            "filename": filename,
            "added_chunks": len(docs),
            "total_chunks": RAG_STATE["chunk_count"],
            "vector_db": "FAISS",
        },
    )


@app.post("/api/rag/ask")
def rag_ask(payload: RagAskIn):
    vs = RAG_STATE["vectorstore"]
    if vs is None:
        return ApiResponse(ok=True, data={"answer": "먼저 문서를 업로드해 주세요.", "sources": []})

    docs = vs.similarity_search(payload.question, k=payload.top_k)
    sources = [{"source": d.metadata.get("source", "doc"), "text": d.page_content} for d in docs]
    ctx = "\n\n".join(f"[{s['source']}] {s['text']}" for s in sources)

    prompt = (
        "아래 검색된 문서 내용만을 근거로 질문에 답하세요. 문서에 없는 내용이면 모른다고 답하세요.\n\n"
        f"검색 문서:\n{ctx}\n\n"
        f"질문: {payload.question}"
    )
    return ApiResponse(ok=True, data={"answer": call_gemini(prompt), "sources": sources})