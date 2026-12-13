from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CommentWebhookIn(BaseModel):
    comment_id: str = Field(..., min_length=1)
    post_id: str = Field(..., min_length=1)
    author: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class ReplySettingsUpdate(BaseModel):
    auto_reply_enabled: Optional[bool] = None
    tone: Optional[str] = None


class TitanicPredictIn(BaseModel):
    Pclass: int = Field(..., ge=1, le=3)
    Sex: str = Field(default="male")
    Age: Optional[float] = Field(default=28.0, ge=0, le=100)
    SibSp: int = Field(default=0, ge=0, le=10)
    Parch: int = Field(default=0, ge=0, le=10)
    Fare: Optional[float] = Field(default=14.45, ge=0)
    Embarked: str = Field(default="S")
    Title: Optional[str] = Field(default=None)


class RagAskIn(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class ApiResponse(BaseModel):
    ok: bool = True
    data: Optional[Dict[str, Any]] = None
    items: Optional[List[Any]] = None
    message: Optional[str] = None