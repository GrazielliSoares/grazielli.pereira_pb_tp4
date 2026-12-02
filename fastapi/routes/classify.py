from pathlib import Path

import joblib
from fastapi import APIRouter, Depends

from models.database_models import User
from models.schemas import ClassifyRequest, ClassifyResponse
from security.authentication import verify_token

router = APIRouter()


# Carrega o modelo treinado uma única vez, na inicialização da aplicação.
# O arquivo é gerado pelo notebook (eda/eda_tp3.ipynb), no Exercício 1 do TP4.
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "artifacts" / "intent_classifier.joblib"

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Modelo não encontrado em {MODEL_PATH}. "
        "Execute o notebook eda/eda_tp3.ipynb para gerar o arquivo."
    )

modelo = joblib.load(MODEL_PATH)


# Classifica a intenção de uma mensagem de atendimento.
# Rota protegida: exige um Bearer Token JWT válido.
@router.post("/classify", response_model=ClassifyResponse)
def classify_intent(
    request: ClassifyRequest,
    user: User = Depends(verify_token),
):
    intent = str(modelo.predict([request.text])[0])
    confidence = float(modelo.predict_proba([request.text]).max())

    return ClassifyResponse(
        intent=intent,
        confidence=round(confidence, 4),
    )