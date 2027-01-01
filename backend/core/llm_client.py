import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables from backend/.env
load_dotenv()

def get_llm(fast_mode: bool = False, temperature: float = 0.2) -> ChatGroq:
    """
    Returns a configured Groq LLM instance.
    - fast_mode=True uses openai/gpt-oss-20b for quick extraction & verification.
    - fast_mode=False uses openai/gpt-oss-120b for complex synthesis, gap analysis, & code.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing! Check your backend/.env file.")

    model_name = "openai/gpt-oss-20b" if fast_mode else "openai/gpt-oss-120b"

    return ChatGroq(
        api_key=api_key,
        model=model_name,
        temperature=temperature
    )

# Quick test block when running this file directly
if __name__ == "__main__":
    llm = get_llm(fast_mode=True)
    response = llm.invoke("In one sentence, confirm you are online and ready to assist with academic research.")
    print("\n[SUCCESS] Groq Response:", response.content)