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
