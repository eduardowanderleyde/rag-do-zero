# RAG do zero, com nota

Código do curso de RAG em Python, em que cada aula melhora o mesmo sistema e mede quantas perguntas ele acerta.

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

## Aviso

A loja e as regras usadas nos exemplos são fictícias.
