# LangChain Projects

Coleção de aplicações que exploram a integração entre **LangChain** e a **API da OpenAI** para construir diferentes tipos de ferramentas baseadas em LLM: chains estruturadas, chat conversacional, roteamento multiagente e RAG sobre documentos.

## Tecnologias

- Python
- LangChain (`langchain-core`, `langchain-community`, `langchain-openai`, `langchain-text-splitters`)
- LangGraph
- OpenAI API (`gpt-3.5-turbo`, `gpt-4o-mini`)
- FAISS (busca vetorial)
- Pydantic

## Instalação

```bash
pip install -r requirements.txt
```

Crie um arquivo `.env` na raiz do projeto com sua chave da OpenAI:

```
OPENAI_API_KEY=sua_chave_aqui
```

---

## 🌍 Recomendador de viagens — `main.py`

Encadeia múltiplas chains para gerar recomendações estruturadas: sugere uma cidade com base em um interesse, busca restaurantes populares nela e recomenda atividades culturais. Usa `PromptTemplate`, `JsonOutputParser` e modelos `Pydantic` (`Destino`, `Restaurantes`) para validar o formato da resposta do modelo.

**Rodar:**
```bash
python main.py
```

**Exemplo de saída:**
```
Confira a arquitetura colonial no Pelourinho, assista a uma roda de capoeira ao
vivo e visite o Mercado Modelo para conhecer o artesanato local. À noite, não
deixe de curtir a música ao vivo em um dos bares do Rio Vermelho.
```

---

## 💬 Chat de viagens — `main_chat.py`

Integração simples com `ChatOpenAI`: envia uma sequência de perguntas e imprime as respostas do modelo, simulando uma conversa.

**Rodar:**
```bash
python main_chat.py
```

**Exemplo de saída:**
```
Usuário: Quero visitar um lugar no Brasil, famoso por praias e cultura. Pode sugerir?
IA: Recomendo Salvador, na Bahia! A cidade combina praias urbanas como a do
Porto da Barra com um centro histórico riquíssimo, o Pelourinho.

Usuário: Qual a melhor época do ano para ir?
IA: Os meses de setembro a março costumam ter menos chuva e temperaturas mais
altas, ideais para aproveitar as praias.
```

---

## 🧭 Roteamento multiagente — `main_langgraph.py`

Grafo construído com **LangGraph**: um nó roteador classifica a pergunta do usuário e decide se ela deve ser respondida pela **Sra. Praia** (especialista em destinos litorâneos) ou pelo **Sr. Montanha** (especialista em trilhas e atividades radicais) — cada um com seu próprio prompt e persona.

**Rodar:**
```bash
python main_langgraph.py
```

**Exemplo real de saída** (pergunta roteada para a Sra. Praia):
```
Olá! Sou a Sra. Praia, sua especialista em viagens para destinos paradisíacos.
Se você está em busca de um lugar no Brasil que combine praias deslumbrantes
com uma rica cultura, eu recomendo fortemente visitar Salvador, na Bahia.

Salvador é famosa por suas praias de águas mornas e cristalinas, como a Praia
do Porto da Barra, Praia de Stella Maris e Praia do Farol da Barra. Além das
belezas naturais, a cidade é um verdadeiro caldeirão cultural, com influências
africanas, indígenas e portuguesas...
```

---

## 📄 RAG sobre documentos — `main_rag.py`

Pipeline de **Retrieval-Augmented Generation**: carrega PDFs, divide o conteúdo em pedaços (`RecursiveCharacterTextSplitter`), gera embeddings com `OpenAIEmbeddings` e indexa tudo num banco vetorial **FAISS**. As respostas são geradas exclusivamente com base nos trechos mais relevantes recuperados para cada pergunta — evitando respostas fora do conteúdo fornecido.

Os PDFs usados como base de conhecimento (guias de benefícios de diferentes categorias de cartão) ficam em `documentos/`.

**Rodar:**
```bash
python main_rag.py
```

**Exemplo de saída** (pergunta sobre item roubado, cartão Gold):
```
Em caso de roubo de um item comprado com o cartão Gold, você deve: guardar o
recibo original da compra, registrar um boletim de ocorrência dentro do prazo
exigido e enviar a documentação pelo site de sinistros. A cobertura de Compra
Protegida vale para os primeiros 30 dias após a compra, com valor máximo de
até USD 200 por incidente.
```

---

## Estrutura

```
├── main.py                # Chains encadeadas com saída estruturada
├── main_chat.py            # Chat simples com OpenAI
├── main_langgraph.py       # Roteamento multiagente com LangGraph
├── main_rag.py              # RAG sobre documentos PDF
├── documentos/               # PDFs usados como base de conhecimento no RAG
├── requirements.txt
└── .env                       # Não versionado — contém a chave da API
```
