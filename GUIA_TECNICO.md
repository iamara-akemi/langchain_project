# Guia Técnico — LangChain Projects

Documento com explicações e pequenos exemplos de cada conceito usado nos 4 scripts do projeto.

---

## 1. `main.py` — Chains encadeadas com saída estruturada

**Conceito principal:** forçar o modelo a responder em um formato específico (JSON validado), em vez de texto livre.

### Definindo o formato esperado com Pydantic
```python
from pydantic import BaseModel, Field

class Destino(BaseModel):
    cidade: str = Field("A cidade recomendada para visitar")
    motivo: str = Field("Motivo pelo qual é interessante visitar essa cidade")
```
Isso descreve exatamente os campos que a resposta da IA deve ter.

### Transformando o modelo em instruções de formatação
```python
from langchain_core.output_parsers import JsonOutputParser

parseador_destino = JsonOutputParser(pydantic_object=Destino)
```
O `parseador_destino.get_format_instructions()` gera um texto (em inglês) que é injetado no prompt, dizendo ao modelo exatamente como formatar o JSON de resposta.

### Montando o prompt com a instrução embutida
```python
from langchain_core.prompts import PromptTemplate

prompt_cidade = PromptTemplate(
    template="Sugira uma cidade dado o meu interesse por {interesse}\n{formato_de_saida}",
    input_variables=["interesse"],
    partial_variables={"formato_de_saida": parseador_destino.get_format_instructions()}
)
```

### Encadeando com o operador `|`
```python
cadeia_1 = prompt_cidade | modelo | parseador_destino
```
Cada peça (`prompt → modelo → parser`) processa a saída da anterior. É o mesmo princípio de um pipe no terminal.

**Ponto de atenção:** ao encadear `cadeia_1 | cadeia_2 | cadeia_3`, a saída de uma vira a entrada da próxima — por isso os nomes das chaves do dicionário retornado por uma etapa precisam bater com as variáveis esperadas pelo prompt da etapa seguinte (ex: `cidade`).

---

## 2. `main_chat.py` — Chat simples com OpenAI

**Conceito principal:** a forma mais direta de conversar com um modelo, sem prompts complexos.

```python
from langchain_openai import ChatOpenAI

modelo = ChatOpenAI(model="gpt-3.5-turbo", api_key=api_key)

resposta = modelo.invoke("Quero visitar um lugar no Brasil, famoso por praias e cultura.")
print(resposta.content)
```
- `.invoke(texto)` envia a mensagem e espera a resposta completa (não é streaming).
- `resposta` é um objeto `AIMessage`; o texto em si fica em `resposta.content`.

---

## 3. `main_langgraph.py` — Roteamento multiagente com LangGraph

**Conceito principal:** montar um fluxo (grafo) onde a IA decide dinamicamente qual "agente" deve responder, em vez de seguir sempre o mesmo caminho.

### Definindo o estado que percorre o grafo
```python
class Estado(TypedDict):
    query: str
    destino: Rota
    resposta: str
```
O `Estado` é o "pacote de dados" que passa de nó em nó, sendo atualizado a cada etapa.

### Um nó que classifica a pergunta
```python
async def no_roteador(estado: Estado, config=RunnableConfig):
    return {"destino": await roteador.ainvoke({"query": estado["query"]}, config)}
```
Esse nó usa `modelo.with_structured_output(Rota)` para obrigar a IA a responder só com `"praia"` ou `"montanha"`.

### Uma função que decide o próximo passo
```python
def escolher_no(estado: Estado) -> Literal["praia", "montanha"]:
    return "praia" if estado["destino"]["destino"] == "praia" else "montanha"
```

### Montando o grafo
```python
grafo = StateGraph(Estado)
grafo.add_node("rotear", no_roteador)
grafo.add_node("praia", no_praia)
grafo.add_node("montanha", no_montanha)

grafo.add_edge(START, "rotear")
grafo.add_conditional_edges("rotear", escolher_no)
grafo.add_edge("praia", END)
grafo.add_edge("montanha", END)

app = grafo.compile()
```
- `add_node` registra cada função como um "passo" possível.
- `add_conditional_edges` é o que torna o fluxo dinâmico: depois do nó `"rotear"`, o grafo chama `escolher_no` para saber se vai pra `"praia"` ou `"montanha"`.

### Rodando o grafo (assíncrono)
```python
async def main():
    resposta = await app.ainvoke({"query": "Quero visitar um lugar famoso por praias e cultura"})
    print(resposta["resposta"])

asyncio.run(main())
```

---

## 4. `main_rag.py` — RAG (Retrieval-Augmented Generation)

**Conceito principal:** em vez de a IA responder só com o que já sabe, ela busca informação em documentos reais antes de responder.

### Carregando múltiplos PDFs de uma vez
```python
from langchain_community.document_loaders import PyPDFLoader

arquivos = ["documentos/GTB_standard_Nov23.pdf", "documentos/GTB_gold_Nov23.pdf", "documentos/GTB_platinum_Nov23.pdf"]

documentos = sum([PyPDFLoader(arquivo).load() for arquivo in arquivos], [])
```
Cada `.load()` retorna uma lista de páginas; o `sum(..., [])` é um truque pra "achatar" as 3 listas em uma só.

### Dividindo em pedaços menores (chunks)
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

pedacos = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=100
).split_documents(documentos)
```
- `chunk_size=1000`: cada pedaço tem no máximo ~1000 caracteres.
- `chunk_overlap=100`: pedaços vizinhos compartilham 100 caracteres, pra não cortar uma ideia no meio.

### Indexando em um banco vetorial
```python
from langchain_community.vectorstores import FAISS

dados_recuperados = FAISS.from_documents(pedacos, embeddings).as_retriever()
```
Cada pedaço de texto vira um vetor numérico (embedding). O FAISS permite buscar rapidamente os vetores mais "parecidos" com a pergunta do usuário.

### Buscando contexto e respondendo só com base nele
```python
def responder(pergunta: str):
    trechos = dados_recuperados.invoke(pergunta)
    contexto = "\n\n".join(um_trecho.page_content for um_trecho in trechos)
    return cadeia.invoke({"query": pergunta, "contexto": contexto})
```
O prompt do sistema (`"Responda usando exclusivamente o conteúdo fornecido"`) instrui o modelo a não inventar informações fora do contexto recuperado.

---

## Glossário rápido

| Termo | O que é |
|---|---|
| `PromptTemplate` | Template de texto com variáveis (`{interesse}`) que vira o prompt final |
| `OutputParser` | Componente que transforma a resposta bruta do modelo em um formato específico (JSON, string, etc.) |
| `\|` (pipe) | Operador do LangChain que encadeia componentes: saída de um vira entrada do próximo |
| `Runnable` | Interface comum a prompts, modelos e parsers — por isso todos podem ser encadeados com `\|` |
| `StateGraph` | Estrutura do LangGraph que representa um fluxo como nós (etapas) e arestas (transições) |
| `Embedding` | Representação numérica (vetor) de um texto, usada para medir similaridade semântica |
| `Vector Store` (FAISS) | Banco de dados otimizado para buscar vetores parecidos rapidamente |
| `RAG` | Padrão onde a IA busca informação relevante antes de gerar a resposta, em vez de confiar só no conhecimento treinado |
