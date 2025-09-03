import ollama
from langchain_ollama import OllamaLLM

# Constants
LOCAL_MODEL: str = "mistral"
PROMPT: str = "What is the capital of Ukraine?"


# Example of using the local llm with ollama app directly
client = ollama.Client()

response = client.generate(
    model=LOCAL_MODEL,
    prompt=PROMPT,
)

print("Model generation started...\n")
print(f"LLM direct response: {response.response}\n")


llm = OllamaLLM(
    model=LOCAL_MODEL,
    temperature=0.0,
)

response = llm.invoke(PROMPT)
print("Model generation with langchain started...\n")
print(f"Response with langchain: {response}\n")
