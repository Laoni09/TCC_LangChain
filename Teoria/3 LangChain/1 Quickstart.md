Estudar LangChain por meio do artigo
executar testes e monitorar pelo LangSmith


https://docs.langchain.com/oss/python/langchain/quickstart

Integrar com LangSmith
```
uv add langchain langchain-ollama black isort 
```

Criar projeto e instalar dependências
```
uv init
uv add langchain deepagents
uv sync
```

### Agente básico
``` env
# configuração do LangSmith
OLLAMA_API_KEY=""
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=
LANGSMITH_PROJECT="Langchain_Quickstart"
```

``` Python
from langchain.agents import create_agent
from langsmith import traceable
from dotenv import load_dotenv

# 1. CARREGAR AS VARIÁVEIS DE AMBIENTE PRIMEIRO
load_dotenv()

@traceable(name="Tool: Clima")
def get_clima(city: str) -> str:
    """Retorna o clima da cidade."""
    return f"Está ensolarado em {city}!"

@traceable(name="Tool: Transito")
def get_transito(city: str) -> str:
    """Retorna as condições de trânsito da cidade"""
    return f"Está movimento em {city}!"

agent = create_agent(
    model="ollama:devstral-2:123b-cloud",
    tools=[get_clima, get_transito],
    system_prompt="Você é um assistente virtual prestativo. Responda sempre em português do Brasil.",
)

def run_llm(message: str):
    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]}
    )
    return result

pergunta = "Quais as condições de trânsito em Toledo?"
result = run_llm(pergunta)

print(result["messages"][-1].content_blocks)
```

- O LLM analisa a pergunta e percebe que não tem a informação do clima em tempo real.
    
- Ele avalia as ferramentas disponíveis e decide usar a `get_weather`, passando o argumento `"San Francisco"`.
    
- O LangChain executa a função Python e devolve o resultado (`"It's always sunny in San Francisco!"`) de volta para o LLM na forma de uma mensagem de ferramenta (ToolMessage).
    
- Com essa nova informação no contexto, o LLM formula a resposta final em linguagem natural.

Onde colocar a tag @traceable?
-> Nas Tools, na função que encapsula o agent.invoke(), função de busca de documentos, funções que tratam retornos de API p transformar em texto legível. 

### Agente no mundo real
``` Python
import urllib.error
import urllib.request

from langchain.agents import create_agent
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

SYSTEM_PROMPT = """You are a literary data assistant.

## Capabilities

- `fetch_text_from_url`: loads document text from a URL into the conversation.
Do not guess line counts or positions—ground them in tool results from the saved file."""


@tool
def fetch_text_from_url(url: str) -> str:
    """Fetch the document from a URL.
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except urllib.error.URLError as e:
        return f"Fetch failed: {e}"
    text = raw.decode("utf-8", errors="replace")
    return text


@tool
def count_lines_with_substring(url: str, substring: str) -> str:
    """Fetch the document from a URL and count how many lines contain a specific substring."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        return f"Fetch failed: {e}"
    
    # O Python faz a contagem de forma 100% precisa e rápida
    lines = text.split('\n')
    count = sum(1 for line in lines if substring in line)
    return f"The substring '{substring}' appears in {count} lines."

@tool
def find_first_line_of_substring(url: str, substring: str) -> str:
    """Fetch the document from a URL and find the 1-based line number of the first occurrence of a substring."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        return f"Fetch failed: {e}"
    
    lines = text.split('\n')
    for i, line in enumerate(lines):
        if substring in line:
            return f"The first occurrence of '{substring}' is on line {i + 1}."
    
    return f"The substring '{substring}' was not found."

checkpointer = InMemorySaver()

model = init_chat_model(
    "devstral-2:123b-cloud",
    model_provider="ollama",
    temperature=0.5,
    timeout=600,
    max_tokens=25000,
    streaming=True,
) 

agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

deep_agent = create_deep_agent(
    model=model,
    tools=[fetch_text_from_url, count_lines_with_substring, find_first_line_of_substring],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

content = f"""Project Gutenberg hosts a full plain-text copy of F. Scott Fitzgerald's The Great Gatsby.
URL: https://www.gutenberg.org/files/64317/64317-0.txt

Answer as much as you can:

1) How many lines in the complete Gutenberg file contain the substring `Gatsby` (count lines, not occurrences within a line, each line ends with a line break).
2) The 1-based line number of the first line in the file that contains `Daisy`.
3) A two-sentence neutral synopsis.

Do your best on (1) and (2). If at any point you realize you cannot **verify** an exact answer with
your available tools and reasoning, do not fabricate numbers: use `null` for that field and spell out
the limitation in `how_you_computed_counts`. If you encounter any errors please report what the error was and what the error message was."""

agent_result = agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "great-gatsby-lc"}},
)
deep_agent_result = deep_agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "great-gatsby-da"}},
)
print(agent_result["messages"][-1].content_blocks)
print("\n")
print(deep_agent_result["messages"][-1].content_blocks)
```

-> As funções count e find foram adicionadas para não estourar a janela de contexto.

The deep agent, on the other hand can:

1. **Plans its approach** using the built-in [`write_todos`](https://docs.langchain.com/oss/python/deepagents/harness#task-planning) tool to break down the research task.
2. **Loads the file** by calling the `fetch_text_from_url` tool to gather information.
3. **Manages context** by using file system tools ([`grep`](https://docs.langchain.com/oss/python/deepagents/harness#virtual-filesystem-access) and [`read_file`](https://docs.langchain.com/oss/python/deepagents/harness#virtual-filesystem-access)).
4. **Spawns subagents** as needed to delegate complex subtasks to specialized subagents.

Deep agents come with a range of commonly useful capabilities already built in, such as planning, file system tools, and subagents.