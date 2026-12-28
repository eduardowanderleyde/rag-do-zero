# RAG do zero, com nota

Código do curso de RAG em Python, em que cada aula melhora o mesmo sistema e mede quantas perguntas ele acerta.

Playlist: https://www.youtube.com/playlist?list=PLVQDlrHpuW6I

## Aula 1

Medir a busca (não precisa de modelo):

```bash
python3 aula-01/rag.py medir
```

Baixar o modelo (precisa do [Ollama](https://ollama.com) instalado e aberto):

```bash
ollama pull gemma3:4b
```

Perguntar:

```bash
python3 aula-01/rag.py perguntar "Posso pagar com Pix?"
```

## Aula 2: embeddings

A busca passa a procurar também pelo sentido, com um modelo de embeddings de 16 MB que já vem no pacote:

```bash
pip install wordllama "tokenizers<0.23"
```

Comparar as buscas na mesma prova:

```bash
python3 aula-02/rag.py medir
```

| Busca | Certo em primeiro lugar |
| --- | --- |
| Palavras | 8 de 10 |
| Sentido | 7 de 10 |
| Palavras e, se não achar nada, sentido | 9 de 10 |

## Aviso

A loja e as regras usadas nos exemplos são fictícias.
