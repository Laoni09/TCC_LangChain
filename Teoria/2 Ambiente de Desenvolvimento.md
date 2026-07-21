UV Python + LangSmith + Ollama

### UV Python
Setup:
https://dev.to/lifeportal20002010/mastering-uv-in-vs-code-the-ultra-fast-python-setup-guide-2n56
#### Permite
* Instalar pacotes mais rapidamente
* Separar pacotes de desenvolvimento e de produção
* Debugar com launch.json
* Integração com Ruff para formatação de código

### Ollama
Setup:
https://chuan-zhang.medium.com/quick-note-how-to-run-llm-locally-7563c6fdd36f

#### Permite
Rodar modelos de IA localmente.

### LangSmith
Setup:
https://chuan-zhang.medium.com/quick-note-how-to-create-a-langchain-application-and-integrated-with-langsmith-for-tracing-6a8e54b1310d
``` env
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=
LANGSMITH_PROJECT="Teste"
```

``` 
uv add python-dotenv
```

``` python
import os
import time
from dotenv import load_dotenv

# 1. CARREGAR AS VARIÁVEIS DE AMBIENTE PRIMEIRO
# Isto vai ler o seu ficheiro .env e injetar o LANGSMITH_API_KEY, etc.
load_dotenv()

# 2. IMPORTAR AS BIBLIOTECAS DEPOIS DO CARREGAMENTO
import ollama
from langsmith import traceable

@traceable
def format_prompt(subject: str) -> list:
    return [
        {"role": "system", "content": "Você é um assistente prestativo e responde de forma concisa."},
        {"role": "user", "content": f"Fale me um pouco sobre: {subject}"}
    ]

@traceable(run_type="llm")
def invoke_llm(messages: list) -> dict:
    response = ollama.chat(
        model="llama3.1:8b", # Certifique-se de que o nome coincide com o que tem instalado
        messages=messages
    )
    return response

@traceable
def parse_output(response: dict) -> str:
    return response["message"]["content"]

@traceable
def run_pipeline(subject: str = "Inteligência Artificial"):
    messages = format_prompt(subject)
    response = invoke_llm(messages)
    final_text = parse_output(response)
    return final_text

if __name__ == "__main__":
    print("Iniciando pipeline...")
    resultado = run_pipeline("Buracos Negros")
    
    print("\n--- Resultado ---")
    print(resultado)
    
    # PAUSA PARA GARANTIR O ENVIO DO TRACE
    print("\nA a aguardar 2 segundos para o LangSmith enviar os traces em segundo plano...")
    time.sleep(2)
    print(f"Concluído! Verifique o separador 'Tracing' no projeto '{os.getenv('LANGSMITH_PROJECT', 'default')}'.")
```

#### Permite
observar cada etapa da execução.

==Proximo Passo== 
Configurar o Groq para rodar algum modelo de IA mais pesado via API

### Groq
Setup:

#### Permite