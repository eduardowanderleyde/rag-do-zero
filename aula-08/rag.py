"""Aula 8: o motor do projeto final. A API (api.py) usa a função responder deste arquivo.

Uso direto:
  python rag.py medir                    # prova conhecida, prova nova e perguntas sem resposta
  python rag.py perguntar "sua pergunta"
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


# 2. Dividir: primeiro em artigos, como na aula 3.
def dividir(linhas):
    artigos, atual, pular = {}, None, False
    for linha in linhas:
        achou = ARTIGO.match(linha)
        if achou:
            atual, pular = f"art. {achou[1]}", False
            artigos[atual] = linha
        elif TITULOS.match(linha):
            pular = True  # títulos e seus nomes não pertencem ao artigo anterior
        elif atual and not pular:
            artigos[atual] += "\n" + linha
    return {nome: t for nome, t in artigos.items() if "(vetado)" not in t[:30].lower()}


ARTIGOS = dividir(carregar())


# A divisão da aula 4: cada linha leva junto o começo do artigo.
def por_linha_com_contexto():
    trechos = []
    for nome, texto in ARTIGOS.items():
        comeco, *resto = texto.split("\n")
        trechos.append((nome, comeco))
        trechos += [(nome, comeco + " " + linha) for linha in resto]
    return trechos


TRECHOS = por_linha_com_contexto()


# 3. A mesma prova: dez perguntas e o artigo que responde cada uma.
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

# A prova final: dez perguntas que nenhuma aula usou para ajustar o sistema.
PROVA_FINAL = [
    ("Um produto com defeito de fabricação me machucou, quem paga?", "art. 12"),
    ("O banco pode mudar o contrato sozinho depois que eu assinei?", "art. 51"),
    ("Recebi em casa um cartão de crédito que não pedi", "art. 39"),
    ("Se eu quitar o financiamento antes, pago menos juros?", "art. 52"),
    ("Quais são os direitos básicos do consumidor?", "art. 6"),
    ("O fabricante precisa vender peças de reposição?", "art. 32"),
    ("Quando o contrato é confuso, vale a interpretação de quem?", "art. 47"),
    ("Posso abrir o processo na cidade onde eu moro?", "art. 101"),
    ("Qual o prazo para pedir indenização por um acidente com o produto?", "art. 27"),
    ("O médico responde por erro mesmo sem ter culpa?", "art. 14"),
]

# Perguntas que a lei não responde: aqui, o certo é dizer que não encontrou.
SEM_RESPOSTA = [
    "Quantos dias de férias o trabalhador tem por ano?",
    "Qual a multa por estacionar em local proibido?",
    "Quanto custa o frete para o Recife?",
    "Com quantos anos posso tirar a carteira de motorista?",
    "Qual é o prazo para declarar o imposto de renda?",
]
SEM_RESPOSTA_FINAL = [
    "Qual é o valor do salário mínimo?",
    "Quais documentos preciso para tirar o passaporte?",
    "Quem pode votar para presidente?",
    "Com quantos anos eu posso me aposentar?",
    "Posso levar o meu cachorro no avião?",
]


def chamar(rota, dados):
    pedido = urllib.request.Request(
        OLLAMA + rota, json.dumps(dados).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=300) as r:
        return json.load(r)


def conversar(prompt, formato=None):
    dados = {"model": MODELO, "messages": [{"role": "user", "content": prompt}],
             "stream": False, "options": {"temperature": 0, "num_ctx": 8192}}
    if formato:  # obriga o modelo a devolver um JSON com esses campos
        dados["format"] = formato
    return chamar("chat", dados)["message"]["content"]


# 4. A busca da aula 1: compara palavras (BM25).
COMUNS = set("a o as os e é de do da dos das em no na para por com um uma qual que "
             "meu minha me posso ate apos sao pode ser".split())


def palavras(texto):
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return [p for p in re.findall(r"\w+", texto) if p not in COMUNS]


def buscar_palavras(pergunta, k=3, k1=1.5, b=0.75):
    docs = [palavras(texto) for _, texto in TRECHOS]
    media = sum(map(len, docs)) / len(docs)
    notas = [0.0] * len(docs)
    for p in palavras(pergunta):
        em_quantos = sum(p in d for d in docs)
        raridade = math.log(1 + (len(docs) - em_quantos + 0.5) / (em_quantos + 0.5))
        for i, doc in enumerate(docs):
            vezes = doc.count(p)
            notas[i] += raridade * vezes * (k1 + 1) / (vezes + k1 * (1 - b + b * len(doc) / media))
    return melhores_artigos(notas, k)


# Vários trechos podem ser do mesmo artigo: vale o melhor trecho de cada um.
def melhores_artigos(notas, k):
    melhor = {}
    for i, ((artigo, _), nota) in enumerate(zip(TRECHOS, notas)):
        if nota > 0 and nota > melhor.get(artigo, (0, 0))[0]:
            melhor[artigo] = (nota, i)
    ordem = sorted(melhor, key=lambda a: melhor[a][0], reverse=True)
    return [(a, melhor[a][1]) for a in ordem][:k]  # o artigo e o seu melhor trecho


# 5. A busca da aula 2: cada texto vira uma lista de números, e textos parecidos ficam próximos.
# cache_dir aponta para o próprio pacote, que já traz o modelo: nada é baixado depois do pip.
_modelo = wordllama.WordLlama.load(
    cache_dir=Path(wordllama.__file__).parent, disable_download=True)


def vetores(textos):
    return [[float(x) for x in v] for v in _modelo.embed(textos)]


def semelhanca(a, b):
    escalar = sum(x * y for x, y in zip(a, b))
    return escalar / (math.hypot(*a) * math.hypot(*b))


_indice = []


def buscar_sentido(pergunta, k=3):
    if not _indice:  # os trechos são convertidos uma vez só
        _indice.extend(vetores([t for _, t in TRECHOS]))
    v = vetores([pergunta])[0]
    return melhores_artigos([semelhanca(v, d) for d in _indice], k)


# 6. A busca híbrida da aula 5: cada artigo ganha 1 / (60 + posição) em cada lista.
# De cada artigo, guardamos o trecho da lista em que ele ficou mais alto.
def buscar_hibrida(pergunta, k=10, amortecedor=60):
    pontos, trecho = {}, {}
    for busca in (buscar_palavras, buscar_sentido):
        for posicao, (artigo, i) in enumerate(busca(pergunta, len(ARTIGOS)), start=1):
            pontos[artigo] = pontos.get(artigo, 0) + 1 / (amortecedor + posicao)
            trecho[artigo] = min(trecho.get(artigo, (posicao, i)), (posicao, i))
    ordem = sorted(pontos, key=pontos.get, reverse=True)[:k]
    return [(a, TRECHOS[trecho[a][1]][1]) for a in ordem]


# 7. O reranking da aula 6: o modelo dá uma nota de 0 a 10 para cada trecho. Agora a nota fica guardada.
FORMATO = {"type": "object", "required": ["nota"], "properties": {"nota": {"type": "integer"}}}


def dar_nota(pergunta, texto):
    prompt = (
        f"Pergunta de um cliente: {pergunta}\n\nTrecho da lei: {texto}\n\n"
        "De 0 a 10, quanto esse trecho responde à pergunta? "
        "0 é nada, 10 é responde por completo."
    )
    return json.loads(conversar(prompt, FORMATO))["nota"]


def reordenar(pergunta, finalistas):
    notas = [(artigo, dar_nota(pergunta, texto)) for artigo, texto in finalistas]
    return sorted(notas, key=lambda x: x[1], reverse=True)  # no empate, vale a ordem da busca


# 8. A nota mínima: nas perguntas da prova, a melhor nota foi sempre 8 ou mais; nas de fora, até 7.
# Esse corte vale para este documento e este modelo. No seu, meça de novo.
NOTA_MINIMA = 8
NAO_ENCONTREI = {"resposta": "Não encontrei a resposta neste documento.", "artigo": None, "citacao": None}
CAMPOS = {"type": "object", "required": ["linha", "resposta"],
          "properties": {"linha": {"type": "integer"}, "resposta": {"type": "string"}}}


# 9. O modelo devolve só o número da linha. Quem mostra a frase é o código, direto do arquivo.
def responder(pergunta):
    melhores = reordenar(pergunta, buscar_hibrida(pergunta, 10))[:3]
    if melhores[0][1] < NOTA_MINIMA:
        return NAO_ENCONTREI
    linhas = [(artigo, l) for artigo, _ in melhores for l in ARTIGOS[artigo].split("\n")]
    numeradas = "\n".join(f"{n}. {l}" for n, (_, l) in enumerate(linhas, start=1))
    dados = json.loads(conversar(
        f"Linhas da lei:\n{numeradas}\n\nPergunta de um cliente: {pergunta}\n\n"
        "Em linha, escreva o número da linha que responde à pergunta, ou 0 se nenhuma responde. "
        "Em resposta, responda ao cliente em uma ou duas frases simples, usando só essa linha.", CAMPOS))
    if not 1 <= dados["linha"] <= len(linhas):
        return NAO_ENCONTREI
    artigo, frase = linhas[dados["linha"] - 1]
    return {"resposta": dados["resposta"], "artigo": artigo, "citacao": frase}


# 10. As duas provas: a conhecida, usada nas aulas, e a final, que o sistema nunca viu.
def medir():
    for nome, perguntas, sem in (("Prova conhecida", PROVA, SEM_RESPOSTA),
                                 ("Prova final", PROVA_FINAL, SEM_RESPOSTA_FINAL)):
        certas = recusas = 0
        print(f"\n== {nome} ==")
        for pergunta, certo in perguntas + [(p, None) for p in sem]:
            fonte = responder(pergunta)["artigo"]
            certas += certo is not None and fonte == certo
            recusas += certo is None and fonte is None
            print("OK  " if fonte == certo else "ERRO", pergunta, "->", fonte or "não encontrei")
        print(f"Citou o artigo certo: {certas} de {len(perguntas)}")
        print(f"Disse que não encontrou, quando devia: {recusas} de {len(sem)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["medir"]:
        medir()
    elif len(sys.argv) == 3 and sys.argv[1] == "perguntar":
        r = responder(sys.argv[2])
        print(r["resposta"])
        if r["artigo"]:
            print(f'\nFonte: {r["artigo"]}\n"{r["citacao"]}"')
    else:
        print(__doc__)
