"""Aula 1: um RAG do zero, sem framework, com nota.

Uso:
  python rag.py medir                    # nota da busca (não precisa de modelo)
  python rag.py perguntar "sua pergunta" # busca + resposta (precisa do Ollama)
"""
import json
import math
import re
import sys
import unicodedata
import urllib.request

MODELO = "gemma3:4b"
URL = "http://localhost:11434/api/chat"

# 1. Os documentos: a política de uma loja fictícia, um trecho por regra.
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

# 2. A prova: perguntas e o trecho que deveria ser encontrado.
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

COMUNS = set("a o as os e é de do da dos das em no na para por com um uma qual que "
             "meu minha me posso ate apos sao pode ser".split())


def palavras(texto):
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return [p for p in re.findall(r"\w+", texto) if p not in COMUNS]


# 3. A busca: BM25, que pontua palavras em comum e dá mais peso às raras.
def buscar(pergunta, k=3, k1=1.5, b=0.75):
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
    return [n for n in ordem if notas[n] > 0][:k]


# 4. A nota: em quantas perguntas o trecho certo apareceu entre os k primeiros?
def medir(k=3):
    acertos = 0
    for pergunta, certo in PROVA:
        achados = buscar(pergunta, k)
        ok = certo in achados
        acertos += ok
        print("OK  " if ok else "ERRO", pergunta, "->", achados or "nada")
    print(f"\nAcertos: {acertos} de {len(PROVA)}")
    return acertos


# 5. A resposta: o modelo só pode usar o que a busca trouxe.
def responder(pergunta):
    achados = buscar(pergunta)
    if not achados:
        return "Não encontrei isso nos documentos."
    contexto = "\n".join(f"[{n}] {TRECHOS[n]}" for n in achados)
    prompt = (
        "Responda usando apenas os trechos abaixo e cite o nome do trecho entre colchetes. "
        "Se a resposta não estiver neles, diga que não encontrou.\n\n"
        f"Trechos:\n{contexto}\n\nPergunta: {pergunta}"
    )
    corpo = json.dumps({
        "model": MODELO,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0},
    }).encode()
    pedido = urllib.request.Request(URL, corpo, {"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=300) as r:
        return json.load(r)["message"]["content"]


if __name__ == "__main__":
    if sys.argv[1:] == ["medir"]:
        medir()
    elif len(sys.argv) == 3 and sys.argv[1] == "perguntar":
        print(responder(sys.argv[2]))
    else:
        print(__doc__)
