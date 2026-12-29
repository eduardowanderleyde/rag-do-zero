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

## Aula 3: um documento de verdade

O documento agora é o Código de Defesa do Consumidor inteiro, dividido em 118 artigos. A instalação é a mesma da aula 2.

Ver os trechos e rodar a prova nova:

```bash
python3 aula-03/rag.py trechos
python3 aula-03/rag.py medir
```

| Busca | Certo em primeiro lugar |
| --- | --- |
| Palavras | 4 de 10 |
| Sentido | 3 de 10 |
| Palavras e, se não achar nada, sentido | 4 de 10 |

O texto em `aula-03/cdc.txt` é o da [Lei 8.078/1990 no site do Planalto](https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm), conferido em 28/12/2026. Para uso oficial, consulte a página.

## Aula 4: tamanho dos trechos

A mesma lei dividida de três jeitos, com a mesma prova:

```bash
python3 aula-04/rag.py medir
```

| Divisão | Trechos | Certo em primeiro lugar | Certo entre os 3 |
| --- | --- | --- | --- |
| Artigo inteiro | 118 | 4 de 10 | 5 de 10 |
| Linha solta | 484 | 3 de 10 | 6 de 10 |
| Linha com o começo do artigo | 484 | 5 de 10 | 8 de 10 |

## Aula 5: busca híbrida

Palavras e sentido na mesma lista, somando as posições de cada busca (Reciprocal Rank Fusion):

```bash
python3 aula-05/rag.py medir
```

| Busca | Primeiro lugar | Entre os 3 | Entre os 10 |
| --- | --- | --- | --- |
| Palavras | 5 de 10 | 8 de 10 | 8 de 10 |
| Sentido | 3 de 10 | 4 de 10 | 6 de 10 |
| Híbrida | 4 de 10 | 7 de 10 | 9 de 10 |

## Aula 6: reranking

A partir daqui a prova usa o modelo, com o Ollama aberto. Ele dá uma nota de 0 a 10 para cada um dos dez finalistas da busca híbrida:

```bash
python3 aula-06/rag.py medir
```

| Ordem | Primeiro lugar | Entre os 3 |
| --- | --- | --- |
| Híbrida | 4 de 10 | 7 de 10 |
| Com reranking | 7 de 10 | 8 de 10 |

O custo é o tempo: quase 8 segundos por pergunta em um notebook.

## Aula 7: resposta com fonte

O sistema recusa a pergunta quando a melhor nota fica abaixo de 8, e mostra a linha da lei que usou:

```bash
python3 aula-07/rag.py medir
```

| Prova | Nota |
| --- | --- |
| Citou o artigo certo | 8 de 10 |
| Recusou as perguntas de fora | 5 de 5 |

## Aula 8: projeto final com chat

```bash
pip install wordllama "tokenizers<0.23" fastapi uvicorn
cd aula-08
uvicorn api:app
```

Abra http://127.0.0.1:8000 no navegador. Para rodar as duas provas:

```bash
python3 rag.py medir
```

| Prova | Citou o artigo certo | Recusou as de fora |
| --- | --- | --- |
| Conhecida | 8 de 10 | 5 de 5 |
| Final, com perguntas novas | 5 de 10 | 5 de 5 |

É um projeto de estudo e não substitui orientação jurídica.

## Aviso

A loja e as regras das aulas 1 e 2 são fictícias.
