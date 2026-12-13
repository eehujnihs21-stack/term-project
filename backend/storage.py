from datetime import datetime
from functools import lru_cache
from typing import Any, Dict

from langchain_community.embeddings import HuggingFaceEmbeddings


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class InMemoryStore:
    def __init__(self) -> None:
        self.comments: Dict[str, Dict[str, Any]] = {}
        self.settings: Dict[str, Any] = {
            "auto_reply_enabled": True,
            "tone": "친절하고 명확한 말투",
        }
        self.rag: Dict[str, Any] = {
            "vectorstore": None,
            "doc_count": 0,
            "chunk_count": 0,
            "raw_texts": [],
        }
        self.titanic_bundle: Dict[str, Any] | None = None


store = InMemoryStore()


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