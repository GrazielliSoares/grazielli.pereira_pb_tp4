"""
Agente de Atendimento ao Cliente — TP4
Projeto de Bloco

Implementa um agente com o OpenAI Agents SDK. O agente possui uma function_tool
que chama o endpoint POST /classify da API FastAPI do projeto (autenticando via
JWT) e demonstra uma conversa com três turnos.

O modelo de linguagem é servido pelo Groq (gratuito), através do endpoint
compatível com a API da OpenAI. O OpenAI Agents SDK permanece o mesmo; apenas o
provedor do modelo é configurado.

Pré-requisitos:
    1. A API FastAPI do projeto deve estar rodando (uvicorn main:app --port 8000).
    2. Instalar as dependências do agente:
           pip install openai-agents requests
    3. Definir as variáveis de ambiente (no CMD use 'set'; no PowerShell use '$env:'):
           set GROQ_API_KEY=sua-chave-do-groq
           set API_USERNAME=usuario1
           set API_PASSWORD=Teste123!Usuario1

Execução:
    python agent_atendimento.py
"""

import os
import asyncio

import requests
from openai import AsyncOpenAI
from agents import (
    Agent,
    Runner,
    function_tool,
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)


# ---------------------------------------------------------------------------
# Configuração do provedor do modelo (Groq via endpoint compatível com a OpenAI)
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError(
        "Defina a variável de ambiente GROQ_API_KEY antes de executar."
    )

# O tracing padrão enviaria dados para a OpenAI e exigiria uma chave OpenAI.
# Como usamos o Groq, ele é desativado.
set_tracing_disabled(True)

cliente_groq = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY,
)

modelo_llm = OpenAIChatCompletionsModel(
    model="openai/gpt-oss-20b",
    openai_client=cliente_groq,
)



# Configuração da API alvo (a própria API do projeto)

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
API_USER = os.getenv("API_USERNAME", "usuario1")
API_PASS = os.getenv("API_PASSWORD", "Teste123!Usuario1")


def _obter_token() -> str:
    """Autentica na API e devolve um Bearer Token JWT."""
    resposta = requests.post(
        f"{API_BASE}/auth/token",
        data={"username": API_USER, "password": API_PASS},
        timeout=10,
    )
    resposta.raise_for_status()
    return resposta.json()["access_token"]


@function_tool
def classificar_intencao(texto: str) -> str:
    """
    Classifica a intenção de uma mensagem de atendimento ao cliente.

    Chama o endpoint POST /classify da API do projeto, autenticado via JWT,
    e retorna a categoria prevista com a probabilidade.
    """
    token = _obter_token()
    resposta = requests.post(
        f"{API_BASE}/classify",
        json={"text": texto},
        headers={"Authorization": f"Bearer {token}"},
        timeout=10,
    )
    resposta.raise_for_status()
    dados = resposta.json()
    saida = (
        f"Categoria prevista: {dados['intent']} "
        f"(confiança {dados['confidence']:.2f})"
    )
    # Evidência: mostra no terminal que a ferramenta (endpoint /classify) foi chamada
    print(f"[ferramenta classificar_intencao] -> {saida}")
    return saida



# Definição do agente de atendimento

agente = Agent(
    name="Assistente de Atendimento",
    model=modelo_llm,
    instructions=(
        "Você é um assistente de atendimento ao cliente de uma empresa de "
        "tecnologia. Para cada mensagem do cliente, utilize a ferramenta "
        "classificar_intencao para identificar a categoria do chamado. "
        "Com base na categoria retornada, responda de forma cordial, breve e "
        "objetiva, confirmando o entendimento e orientando o próximo passo. "
        "Responda sempre em português."
    ),
    tools=[classificar_intencao],
)


async def main():
    # Conversa de demonstração com três turnos
    mensagens = [
        "Olá, fui cobrado duas vezes na fatura deste mês.",
        "Também não estou conseguindo acessar minha conta no aplicativo.",
        "Entendi. Por fim, gostaria de cancelar a minha assinatura.",
    ]

    conversa = []
    for i, mensagem in enumerate(mensagens, start=1):
        conversa.append({"role": "user", "content": mensagem})

        resultado = await Runner.run(agente, conversa)

        print(f"\n===== Turno {i} =====")
        print(f"Cliente: {mensagem}")
        print(f"Assistente: {resultado.final_output}")

        # Mantém o histórico para o próximo turno
        conversa = resultado.to_input_list()


if __name__ == "__main__":
    asyncio.run(main())
