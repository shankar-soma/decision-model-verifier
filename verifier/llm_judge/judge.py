"""Swappable LLM backend for semantic checks, called through the HF Inference API."""
import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

DEFAULT_MODEL = "deepseek-ai/DeepSeek-V3"


class LLMJudge:
    def __init__(self, model: str = DEFAULT_MODEL, token: str | None = None):
        self.model = model
        self.client = InferenceClient(model=model, token=token or os.environ.get("HF_TOKEN"))

    def call(self, prompt: str, temperature: float = 0.0, max_tokens: int = 512) -> str:
        response = self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content
