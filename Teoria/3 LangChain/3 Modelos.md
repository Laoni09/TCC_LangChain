Além da geração de texto, muitos modelos suportam:
- [Chamada de ferramenta](https://docs.langchain.com/oss/python/langchain/models#tool-calling) - chamando ferramentas externas (como consultas de bancos de dados ou chamadas de API) e usar resultados em suas respostas.
- [Saída estruturada](https://docs.langchain.com/oss/python/langchain/models#structured-output) - onde a resposta do modelo é restringida a seguir um formato definido.
- [Multimodalidade](https://docs.langchain.com/oss/python/langchain/models#multimodal) - processar e retornar dados que não sejam texto, como imagens, áudio e vídeo.
- [Raciocínio](https://docs.langchain.com/oss/python/langchain/models#reasoning) - modelos realizam raciocínio de várias etapas para chegar a uma conclusão.

são o motor de raciocínio dos [agentes](https://docs.langchain.com/oss/python/langchain/agents).
![[Pasted image 20260615153304.png]]

### Parâmetros
``` Python
model = init_chat_model(
    "claude-sonnet-4-6",
    # Kwargs passed to the model:
    temperature=0.7,
    timeout=30,
    max_tokens=1000,
    max_retries=6,  # Default; increase for unreliable networks
)
```
For long-running agent graphs on unreliable networks, consider higher `max_retries` (for example 10–15) and a [checkpointer](https://docs.langchain.com/oss/python/langgraph/persistence) so that progress is preserved across failures.

#### Invoke
``` Python
conversation = [
    {"role": "system", "content": "You are a helpful assistant that translates English to French."},
    {"role": "user", "content": "Translate: I love programming."},
    {"role": "assistant", "content": "J'adore la programmation."},
    {"role": "user", "content": "Translate: I love building applications."}
]

response = model.invoke(conversation)
print(response)  # AIMessage("J'adore créer des applications.")
```

#### Stream 
Resposta em tempo real
``` Python
for chunk in model.stream("Why do parrots have colorful feathers?"):
    print(chunk.text, end="|", flush=True)
```

#### Batch
Batching a collection of independent requests to a model can significantly improve performance and reduce costs, as the processing can be done in parallel.
``` Python
# retorna um por um
responses = model.batch([
    "Why do parrots have colorful feathers?",
    "How do airplanes fly?",
    "What is quantum computing?"
])
for response in responses:
    print(response)

# retorna tudo ao final
for response in model.batch_as_completed([
    "Why do parrots have colorful feathers?",
    "How do airplanes fly?",
    "What is quantum computing?"
]):
    print(response)
```

### Tool calling
Ferramentas são pares de:
- Um esquema, incluindo o nome da ferramenta, uma descrição e/ou definições de argumento (muitas vezes um esquema JSON)
- A function or coroutine to execute.

![[Pasted image 20260615154840.png]]

Alguns modelos têm tools próprias!

``` Python
from langchain.tools import tool

@tool
def get_weather(location: str) -> str:
    """Get the weather at a location."""
    return f"It's sunny in {location}."


model_with_tools = model.bind_tools([get_weather])

response = model_with_tools.invoke("What's the weather like in Boston?")
for tool_call in response.tool_calls:
    # View tool calls made by the model
    print(f"Tool: {tool_call['name']}")
    print(f"Args: {tool_call['args']}")
```

==Testar em código==
Formas comuns de chamada de tools
-> Tool execution loop
``` Python
# Bind (potentially multiple) tools to the model
model_with_tools = model.bind_tools([get_weather])

# Step 1: Model generates tool calls
messages = [{"role": "user", "content": "What's the weather in Boston?"}]
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

# Step 2: Execute tools and collect results
for tool_call in ai_msg.tool_calls:
    # Execute the tool with the generated arguments
    tool_result = get_weather.invoke(tool_call)
    messages.append(tool_result)

# Step 3: Pass results back to model for final response
final_response = model_with_tools.invoke(messages)
print(final_response.text)
# "The current weather in Boston is 72°F and sunny."
```

-> Forcing tool calls
``` Python
model_with_tools = model.bind_tools([tool_1], tool_choice="tool_1")
```

-> Parallel tool calls
``` Python
model_with_tools = model.bind_tools([get_weather])

response = model_with_tools.invoke(
    "What's the weather in Boston and Tokyo?"
)


# The model may generate multiple tool calls
print(response.tool_calls)
# [
#   {'name': 'get_weather', 'args': {'location': 'Boston'}, 'id': 'call_1'},
#   {'name': 'get_weather', 'args': {'location': 'Tokyo'}, 'id': 'call_2'},
# ]


# Execute all tools (can be done in parallel with async)
results = []
for tool_call in response.tool_calls:
    if tool_call['name'] == 'get_weather':
        result = get_weather.invoke(tool_call)
    ...
    results.append(result)
```
-> Streaming tool calls 
``` Python
for chunk in model_with_tools.stream(
    "What's the weather in Boston and Tokyo?"
):
    # Tool call chunks arrive progressively
    for tool_chunk in chunk.tool_call_chunks:
        if name := tool_chunk.get("name"):
            print(f"Tool: {name}")
        if id_ := tool_chunk.get("id"):
            print(f"ID: {id_}")
        if args := tool_chunk.get("args"):
            print(f"Args: {args}")

# Output:
# Tool: get_weather
# ID: call_SvMlU1TVIZugrFLckFE2ceRE
# Args: {"lo
# Args: catio
# Args: n": "B
# Args: osto
# Args: n"}
# Tool: get_weather
# ID: call_QMZdy6qInx13oWKE7KhuhOLR
# Args: {"lo
# Args: catio
# Args: n": "T
# Args: okyo
# Args: "}
```

==Continuar com structured output==
