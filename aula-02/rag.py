"""Aula 2: a mesma prova, agora com busca por significado (embeddings).

Antes de rodar: pip install wordllama "tokenizers<0.23"
(o modelo de embeddings tem 16 MB e já vem no pacote; o Ollama só é usado para responder)

Uso:
  python rag.py medir                    # compara as três buscas na mesma prova
  python rag.py perguntar "sua pergunta" # busca combinada + resposta
"""
import json
import math
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import wordllama

MODELO = "gemma3:4b"
OLLAMA = "http://localhost:11434/api/"

# 1. Os documentos e a prova são os mesmos da aula 1.
TRECHOS = {
    "devolucao": "Devolução: o cliente pode devolver o produto em até 7 dias após o recebimento.",
    "troca": "Troca por defeito: produtos com defeito são trocados em até 30 dias.",
    "frete": "Frete grátis para compras acima de 200 reais.",
    "entrega": "Prazo de entrega: 5 dias úteis para capitais e 10 dias úteis para o interior.",
    "pagamento": "Formas de pagamento: Pix, boleto e cartão em até 6 vezes sem juros.",
    "cancelamento": "Cancelamento: o pedido pode ser cancelado antes do envio.",
    "garantia": "Garantia: eletrônicos têm garantia de 12 meses.",
    "atendimento": "Atendimento: segunda a sexta, das 9h às 18h, por chat ou telefone.",
}

PROVA = [
    ("Qual é o prazo de entrega para o interior?", "entrega"),
    ("Posso pagar com Pix?", "pagamento"),
    ("O frete é grátis?", "frete"),
    ("Qual é a garantia de eletrônicos?", "garantia"),
    ("Qual o horário de atendimento?", "atendimento"),
    ("Meu produto veio com defeito, e agora?", "troca"),
    ("Me arrependi da compra, consigo meu dinheiro de volta?", "devolucao"),
    ("Dá para parcelar?", "pagamento"),
    ("Desisti do pedido, ainda não foi enviado", "cancelamento"),
    ("A televisão quebrou depois de seis meses", "garantia"),
]


def chamar(rota, dados):
    pedido = urllib.request.Request(
        OLLAMA + rota, json.dumps(dados).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=300) as r:
        return json.load(r)


# 2. A busca da aula 1: compara palavras (BM25).
COMUNS = set("a o as os e é de do da dos das em no na para por com um uma qual que "
             "meu minha me posso ate apos sao pode ser".split())


def palavras(texto):
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return [p for p in re.findall(r"\w+", texto) if p not in COMUNS]


def buscar_palavras(pergunta, k=3, k1=1.5, b=0.75):
    docs = {nome: palavras(t) for nome, t in TRECHOS.items()}
    media = sum(map(len, docs.values())) / len(docs)
    notas = {}
    for nome, doc in docs.items():
        nota = 0
        for p in palavras(pergunta):
            em_quantos = sum(p in d for d in docs.values())
            raridade = math.log(1 + (len(docs) - em_quantos + 0.5) / (em_quantos + 0.5))
            vezes = doc.count(p)
            nota += raridade * vezes * (k1 + 1) / (vezes + k1 * (1 - b + b * len(doc) / media))
        notas[nome] = nota
    ordem = sorted(notas, key=notas.get, reverse=True)
    return [(n, notas[n]) for n in ordem if notas[n] > 0][:k]


# 3. A busca nova: cada texto vira uma lista de números, e textos parecidos ficam próximos.
# cache_dir aponta para o próprio pacote, que já traz o modelo: nada é baixado depois do pip.
_modelo = wordllama.WordLlama.load(
    cache_dir=Path(wordllama.__file__).parent, disable_download=True)


def vetores(textos):
    return [[float(x) for x in v] for v in _modelo.embed(textos)]


def semelhanca(a, b):
    escalar = sum(x * y for x, y in zip(a, b))
    return escalar / (math.hypot(*a) * math.hypot(*b))


_indice = {}


def buscar_significado(pergunta, k=3):
    if not _indice:  # os documentos são convertidos uma vez só
        _indice.update(zip(TRECHOS, vetores(list(TRECHOS.values()))))
    v = vetores([pergunta])[0]
    notas = {nome: semelhanca(v, d) for nome, d in _indice.items()}
    ordem = sorted(notas, key=notas.get, reverse=True)
    return [(n, notas[n]) for n in ordem][:k]


# 4. A combinação: primeiro as palavras; se nenhuma bater, o significado.
def buscar(pergunta, k=3):
    return buscar_palavras(pergunta, k) or buscar_significado(pergunta, k)


# 5. A nota, mais exigente que na aula 1: o trecho certo precisa vir em primeiro lugar.
# A busca por significado sempre devolve k trechos, então "está entre os 3" ficaria fácil.
def medir():
    buscas = [("Palavras", buscar_palavras), ("Significado", buscar_significado),
              ("Combinada", buscar)]
    for nome, funcao in buscas:
        primeiro = entre3 = 0
        print(f"\n== {nome} ==")
        for pergunta, certo in PROVA:
            achados = funcao(pergunta)
            nomes = [n for n, _ in achados]
            ok = nomes[:1] == [certo]
            primeiro += ok
            entre3 += certo in nomes
            print("OK  " if ok else "ERRO", pergunta, "->",
                  ", ".join(f"{n} {s:.2f}" for n, s in achados) or "nada")
        print(f"Em primeiro lugar: {primeiro} de {len(PROVA)} | Entre os 3: {entre3} de {len(PROVA)}")


# 6. A resposta continua igual: o modelo só pode usar o que a busca trouxe.
def responder(pergunta):
    contexto = "\n".join(f"[{n}] {TRECHOS[n]}" for n, _ in buscar(pergunta))
    prompt = (
        "Responda usando apenas os trechos abaixo e cite o nome do trecho entre colchetes. "
        "Se a resposta não estiver neles, diga que não encontrou.\n\n"
        f"Trechos:\n{contexto}\n\nPergunta: {pergunta}"
    )
    return chamar("chat", {
        "model": MODELO,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0},
    })["message"]["content"]


if __name__ == "__main__":
    if sys.argv[1:] == ["medir"]:
        medir()
    elif len(sys.argv) == 3 and sys.argv[1] == "perguntar":
        print(responder(sys.argv[2]))
    else:
        print(__doc__)
