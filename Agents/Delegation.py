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
    
    # O modelo vai enviar a query, mas nós ignoramos ela e sempre retornamos o nosso texto fixo simulado.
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
                    "model": "ollama:devstral-2:123b-cloud", 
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