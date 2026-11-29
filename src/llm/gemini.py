"""Step 10: Gemini-ku prompt anuppi answer vaangum. Busy-na vera model try pannum."""
import os
import time


class GeminiLLM:
    def __init__(self, model: str):
        key = os.getenv("GEMINI_API_KEY")
        if not key or key == "paste_your_key_here":
            raise RuntimeError(".env file-la GEMINI_API_KEY podunga")
        from google import genai

        self.client = genai.Client(api_key=key)
        self.models = list(dict.fromkeys([model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]))

    def generate(self, prompt: str) -> str:
        from google.genai import errors

        for model in self.models:
            try:
                print(f"Trying {model}...")
                response = self.client.models.generate_content(model=model, contents=prompt)
                return response.text or "(model empty answer kuduthuchu)"
            except errors.ServerError as e:
                print(f"{model} busy ({e.code}).")
                time.sleep(5)
        raise RuntimeError("Ella models-um busy. Konjam neram kazhichu try pannunga.")