==Agente== é um modelo chamando ferramentas em loop até que uma determinada tarefa esteja concluída.

Agente = Model + Harness
buscar para o modelo certo o contexto certo no momento certo.

Harness: prompts, tools, middleware

==Middleware== permite prompts dinâmicos

``` Python
agent = create_agent(
    "openai:gpt-5.4",
    tools=tools,
    system_prompt="You are a helpful assistant. Be concise and accurate.",
)
```

### Saída estruturada
``` Python
from pydantic import BaseModel
from langchain.agents import create_agent

class Answer(BaseModel):
    summary: str
    confidence: float

agent = create_agent("openai:gpt-5.4", tools=tools, response_format=Answer)
result = agent.invoke({"messages": [{"role": "user", "content": "Summarize AI trends"}]})
result["structured_response"]  # Answer(summary=..., confidence=...)
```

### Invoke

``` Python
from langchain.agents import create_agent
from langchain_core.utils.uuid import uuid7
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="ollama:devstral-2",
    tools=[],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": str(uuid7())}}

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]},
    config=config,
)

# A follow-up turn on the same conversation: reuse the same thread_id to keep history
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What about tomorrow?"}]},
    config=config,
)
```
All agents include a [sequence of messages](https://docs.langchain.com/oss/python/langgraph/use-graph-api#messagesstate) in their state; to invoke the agent, pass a new message along with a `thread_id` so the agent can persist and resume conversation history:
#### Invoke com contexto
``` python
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_core.utils.uuid import uuid7
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver


@dataclass
class Context:
    user_id: str


agent = create_agent(
    model="ollama:devstral-2",
    tools=[],
    context_schema=Context,
    checkpointer=InMemorySaver(),
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]},
    config={"configurable": {"thread_id": str(uuid7())}},
    context=Context(user_id="user-123"),
)
```
`thread_id` scopes the _conversation_ (message history, checkpoints), while `context` carries _per-run_ data your tools and middleware read at invocation time.

==Continuar com configure the harness==

### Configurando o Harness
Os agentes são úteis quando podem agir – não apenas gerar texto: ferramentas que ele pode chamar, um sistema de arquivos para ler e gravar arquivos entre turnos e execução de código para executar scripts ou comandos shell.

#### Gestão de contexto
A Summarization comprime o histórico antes que o transbordamento atinja; a Memory carrega instruções persistentes na inicialização, de modo que o conhecimento seja transmitido através de sessões; Skills sob demanda, em vez de carregar tudo antecipadamente.
``` python
from deepagents.backends import StateBackend
from deepagents.middleware import FilesystemMiddleware, MemoryMiddleware, SkillsMiddleware, SummarizationMiddleware

backend = StateBackend()
model = "ollama:devstral-2"

agent = create_agent(
    model=model,
    tools=[search],
    middleware=[
        FilesystemMiddleware(backend=backend),
        SummarizationMiddleware(model=model, backend=backend),
        MemoryMiddleware(backend=backend, sources=["./AGENTS.md"]),
        SkillsMiddleware(backend=backend, sources=["./skills/"]),
    ],
)
```

#### Planejamento e delegação
Tarefas complexas geralmente excedem o que uma janela de contexto pode lidar. Solução: quebrar a tarefa em trabalhos menores e delegar para subagentes (em paralelo).
Agente principal: orquestrador
Sub-agentes: executam tarefas específicas.
``` python
from deepagents.backends import StateBackend
from deepagents.middleware import FilesystemMiddleware
from deepagents.middleware.subagents import SubAgentMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware
from langchain.tools import tool
from dotenv import load_dotenv

# 1. CARREGAR AS VARIÁVEIS DE AMBIENTE PRIMEIRO
load_dotenv()

@tool
def search(query: str) -> str:
    """Pesquisa na internet por eventos atuais, notícias e informações em tempo real."""
    
    resposta = """
        Os maiores favoritos ao título da Copa do Mundo de 2026 são Espanha, França, Argentina e Inglaterra. 
        A Espanha lidera o favoritismo devido à conquista da Eurocopa e ao topo do ranking da FIFA, 
        enquanto Argentina e França chegam consolidadas como potências recentes. O Brasil corre por fora na disputa.
    """
    return resposta

backend = StateBackend()

agent = create_agent(
    # O modelo mais forte orquestrador
    model="ollama:devstral-2:123b-cloud", 
    tools=[search],
    system_prompt="Você é um assistente orquestrador. Para perguntas sobre o mundo real, esportes ou notícias atuais, VOCÊ DEVE delegar a pesquisa para o subagente 'researcher'.",
    middleware=[
        FilesystemMiddleware(backend=backend),
        TodoListMiddleware(),
        SubAgentMiddleware(
            backend=backend,
            subagents=[
                {
                    "name": "researcher",
                    "description": "Pesquisador especialista.",
                    "system_prompt": "Você é um pesquisador. Você DEVE usar a ferramenta 'search' para responder a qualquer pergunta. NUNCA responda usando seu conhecimento prévio. Retorne apenas o resumo das informações encontradas pela ferramenta.",
                    "tools": [search],
                    "model": "ollama:llama3.1:8b", 
                    "middleware": [],
                }
            ],
        ),
    ],
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Quais os favoritos da Copa do Mundo?"}]}
)

print(result["messages"][-1].content_blocks)
```

-> TodoListMiddleware(): intercepta a entrada do user e força o agente a pausar e planejar antes de agir (lista de to-do).
-> FilesystemMiddleware(backend=backend): inteja um ferramentas para interagir com o SO. Backend salva na memória o estado do sistema de arquivos.

#### Fault Tolerance
==Produção==
Middleware que controla falhas a nível de infraestrutura para que a lógica não precise de try/catch em toda chamada.
```Python
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, ToolRetryMiddleware
from langchain.tools import tool


@tool
def search(query: str) -> str:
    """Search for a query and return a short summary."""
    return f"Search results for: {query}"


agent = create_agent(
    model="ollama:devstral-2",
    tools=[search],
    middleware=[
        ModelRetryMiddleware(max_retries=3),
        ToolRetryMiddleware(max_retries=2),
    ],
)
```
#### Guardrails
Protege dados sensível (email etc)
``` Python
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware
from langchain.tools import tool


@tool
def search(query: str) -> str:
    """Search for a query and return a short summary."""
    return f"Search results for: {query}"


agent = create_agent(
    model="ollama:devstral-2",
    tools=[search],
    middleware=[PIIMiddleware("email")],
)
```
#### Steering
Human in the loop: the agent pauses and waits; a human approves, edits, or rejects; execution continues.
``` Python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool


@tool
def search(query: str) -> str:
    """Search for a query and return a short summary."""
    return f"Search results for: {query}"


agent = create_agent(
    model="ollama:devstral-2",
    tools=[search],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"write_file": True})],
)
```

