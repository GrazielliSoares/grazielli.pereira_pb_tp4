from pydantic import BaseModel, ConfigDict


class Token(BaseModel):
    access_token: str
    token_type: str


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


class PredictResponse(BaseModel):
    intent: str
    confidence: float


# Schemas do endpoint POST /classify (TP4)
class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


class ClassifyResponse(BaseModel):
    intent: str
    confidence: float