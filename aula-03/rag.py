"""Aula 3: um documento de verdade, o Código de Defesa do Consumidor (CDC).

Antes de rodar: pip install wordllama "tokenizers<0.23"
O arquivo cdc.txt, nesta pasta, tem o texto da Lei 8.078/1990 publicado pelo Planalto:
https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm

Uso:
  python rag.py trechos                  # mostra como o documento foi dividido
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

# 1. Carregar: o texto vem de um arquivo, e o que não é artigo fica de fora.
TITULOS = re.compile(r"^(T[ÍI]TULO|CAP[ÍI]TULO|SE[ÇC][ÃA]O)\b")
ARTIGO = re.compile(r"^Art\. ?(\d+(?:-[A-Z])?)")


def carregar(arquivo=Path(__file__).parent / "cdc.txt"):
    linhas = arquivo.read_text(encoding="utf-8").splitlines()
    fim = next(i for i, l in enumerate(linhas) if l.startswith("Brasília,"))
    return linhas[:fim]


# 2. Dividir: cada artigo, com seus parágrafos e incisos, vira um trecho.
def dividir(linhas):
    trechos, atual, pular = {}, None, False
    for linha in linhas:
        achou = ARTIGO.match(linha)
        if achou:
            atual, pular = f"art. {achou[1]}", False
            trechos[atual] = linha
        elif TITULOS.match(linha):
            pular = True  # títulos e seus nomes não pertencem ao artigo anterior
        elif atual and not pular:
            trechos[atual] += "\n" + linha
    return {nome: t for nome, t in trechos.items() if "(vetado)" not in t[:30].lower()}


TRECHOS = dividir(carregar())

# 3. A prova nova: dez perguntas e o artigo que responde cada uma.
PROVA = [
    ("Comprei pela internet e me arrependi, posso devolver?", "art. 49"),
    ("Qual o prazo para reclamar de um produto durável com defeito?", "art. 26"),
    ("A loja pode me obrigar a levar outro produto junto?", "art. 39"),
    ("Fui cobrado a mais, tenho direito a receber em dobro?", "art. 42"),
    ("O que é propaganda enganosa?", "art. 37"),
    ("A oferta anunciada obriga o fornecedor?", "art. 30"),
    ("Quem é considerado consumidor?", "art. 2"),
    ("O conserto passou de trinta dias, e agora?", "art. 18"),
    ("Meu nome foi para o cadastro de devedores sem aviso", "art. 43"),
    ("A empresa precisa entregar um orçamento antes do serviço?", "art. 40"),
]


def chamar(rota, dados):
    pedido = urllib.request.Request(
        OLLAMA + rota, json.dumps(dados).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=300) as r:
        return json.load(r)


# 4. A busca da aula 1: compara palavras (BM25).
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


# 5. A busca da aula 2: cada texto vira uma lista de números, e textos parecidos ficam próximos.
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


# 6. A combinação: primeiro as palavras; se nenhuma bater, o significado.
def buscar(pergunta, k=3):
    return buscar_palavras(pergunta, k) or buscar_significado(pergunta, k)


# 7. A nota: o trecho certo precisa vir em primeiro lugar.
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


# 8. A resposta continua igual: o modelo só pode usar o que a busca trouxe.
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
    if sys.argv[1:] == ["trechos"]:
        for nome, texto in TRECHOS.items():
            print(f"{nome:<10} {len(texto):>5} letras  {texto[:70]}...")
        print(f"{len(TRECHOS)} trechos")
    elif sys.argv[1:] == ["medir"]:
        medir()
    elif len(sys.argv) == 3 and sys.argv[1] == "perguntar":
        print(responder(sys.argv[2]))
    else:
        print(__doc__)
