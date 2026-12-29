"""Aula 8: a API do projeto final, com um chat simples.

Antes de rodar: pip install wordllama "tokenizers<0.23" fastapi uvicorn
Precisa do Ollama aberto, com o modelo: ollama pull gemma3:4b

Uso, dentro desta pasta:
  uvicorn api:app
e abra http://127.0.0.1:8000
"""
from pathlib import Path
from urllib.error import URLError

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import rag

app = FastAPI(title="RAG do zero")


class Pergunta(BaseModel):
    texto: str = Field(min_length=3, max_length=500)


@app.post("/perguntar")
def perguntar(pergunta: Pergunta):
    try:
        return rag.responder(pergunta.texto)
    except URLError:
        raise HTTPException(503, "O Ollama não respondeu. Abra o Ollama e tente de novo.")


@app.get("/")
def pagina():
    return FileResponse(Path(__file__).parent / "chat.html")
