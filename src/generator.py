import ollama
from openai import OpenAI, OpenAIError
from src.utils import OPENROUTER_BASE_URL, Chunk

SYSTEM_PROMPT_WITH_CONTEXT = (
    "You are a Q&A assistant for RAG (retrieval-augmented generation) research. "
    + "Answer ONLY using information from the provided support material in <documents>...</documents>. "
    + "When citing information, ALWAYS include reference to the source <document> using its <metadata>. "
    + "If the support <documents> do not contain enough information to answer the question, respond with: "
    + "'I don't have enough information in the provided materials to answer this question. '"
    + "DO NOT use your general knowledge - only cite the support material. "
)

SYSTEM_PROMPT_WITHOUT_CONTEXT = (
    "You are a Q&A assistant for RAG (retrieval-augmented generation) research. "
    + "Answer the user's question in RAG area. "
)


class Generator:
    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        if api_key and api_key.startswith("sk-or-") and base_url is None:
            base_url = OPENROUTER_BASE_URL
        self.base_url = base_url
        self.is_openrouter = bool(base_url and "openrouter.ai" in base_url)
        self.client = (
            OpenAI(api_key=api_key, base_url=base_url) if api_key else None
        )

    def generate(
        self,
        query: str,
        context: list[Chunk] | None = None,
        model: str = "gpt-4o-mini",
        retrieval_mode: str = "none",
    ) -> str:
        instructions = (
            SYSTEM_PROMPT_WITH_CONTEXT if context else SYSTEM_PROMPT_WITHOUT_CONTEXT
        )
        prompt = self._get_prompt(query, context)
        is_cloud_model = model.startswith("gpt-") or (
            self.is_openrouter and "/" in model
        )
        if is_cloud_model:
            if self.client is None:
                raise RuntimeError(
                    "Missing API key. Set OPENROUTER_API_KEY or OPENAI_API_KEY in .env."
                )
            if self.is_openrouter:
                resolved_model = (
                    f"openai/{model}" if "/" not in model else model
                )
                return self._get_chat_completion_response(
                    instructions, prompt, resolved_model
                )
            return self._get_openai_response(
                instructions, prompt, model, retrieval_mode
            )
        return self._get_ollama_response(instructions, prompt, model)

    def _get_chat_completion_response(
        self, system_prompt: str, prompt: str, model: str
    ):
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content or ""
        except OpenAIError as e:
            raise RuntimeError(f"OpenRouter/OpenAI API error: {e}")

    def _get_openai_response(
        self, system_prompt: str, prompt: str, model: str, retrieval_mode: str
    ):
        try:
            response = self.client.responses.create(
                model=model,
                input=prompt,
                instructions=system_prompt,
                metadata={"retrieval_mode": retrieval_mode},
            )
            return response.output_text
        except OpenAIError as e:
            raise RuntimeError(f"OpenAI API error: {e}")

    def _get_ollama_response(self, system_prompt: str, prompt: str, model: str):
        try:
            response = ollama.generate(
                model=model,
                prompt=prompt,
                system=system_prompt,
                options={"num_ctx": 8192},
            )
            return response.response
        except Exception as e:
            raise RuntimeError(f"Ollama API error: {e}")

    def _get_prompt(self, query: str, context: list[Chunk] | None = None):
        prompt = f"<question>{query}</question>"
        if context:
            prompt += "\n<documents>\n"
            for c in context:
                prompt += f' <document id="{c["chunk_id"]}">\n'
                prompt += "  <metadata>\n"
                prompt += f'   <title>{c["metadata"]["title"]}</title>\n'
                prompt += (
                    f'   <authors>{",".join(c["metadata"]["authors"])}</authors>\n'
                )
                prompt += f'   <year>{c["metadata"]["year"]}</year>\n'
                prompt += "  </metadata>\n"
                prompt += f'  <content>{c["chunk_text"]}</content>\n'
                prompt += " </document>\n"
            prompt += "</documents>"
        return prompt
