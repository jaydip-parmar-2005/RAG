from sentence_transformers import SentenceTransformer
import json
import os
from contextlib import redirect_stdout, redirect_stderr
from typing import Union, List, Dict
import subprocess
from openai import OpenAI

# Load a pretrained model from Hugging Face
model = SentenceTransformer("BAAI/bge-base-en-v1.5", cache_folder = ".models")


def get_proxy_url():
    """
    Get the proxy URL from environment variable or fall back to Together.ai endpoint.
    Uses TOGETHER_BASE_URL environment variable set in Dockerfile.
    Defaults to https://api.together.xyz/ if not set.
    """
    return os.environ.get('TOGETHER_BASE_URL', 'https://api.together.xyz/')

def get_proxy_headers():
    """
    Get the appropriate headers for API calls based on the platform.
    Returns Authorization header with Together API key if available.
    """
    return {"Authorization": os.environ.get("TOGETHER_API_KEY", "")}

def get_together_key():
    """
    Get the Together API key from environment variables.
    """
    return os.environ.get("TOGETHER_API_KEY", "")

# Define utility functions and classes
def generate_embedding(prompt):
    """Embed a string (returns one vector) or a list of strings (returns a list of vectors)
    locally with BAAI/bge-base-en-v1.5."""
    return model.encode(prompt).tolist()


# ---------------------------------------------------------------------------
# Helpers for running the lab against Weaviate Cloud.
# The cloud cannot call a server on your PC, so instead of Weaviate's
# text2vec-transformers / reranker-transformers modules we compute the vectors
# and the rerank scores here in Python and send the vectors to Weaviate.
# ---------------------------------------------------------------------------

def object_to_text(properties: dict, source_properties: List[str]) -> str:
    """Build the text that gets vectorized for an object, like Weaviate does with
    vectorize_property_name=True: 'place: Paris state: ... description: ...'."""
    return " ".join(f"{p}: {properties[p]}" for p in source_properties if properties.get(p) is not None)


_reranker = None

def rerank_objects(objects, query: str, prop: str):
    """Rerank Weaviate result objects by how well objects[i].properties[prop] matches
    `query`, using the BAAI/bge-reranker-base model locally. Highest score first."""
    global _reranker
    if _reranker is None:
        from FlagEmbedding import FlagReranker
        _reranker = FlagReranker('BAAI/bge-reranker-base', cache_dir=".models", use_fp16=False)
    if not objects:
        return []
    scores = _reranker.compute_score([(query, str(o.properties.get(prop, ""))) for o in objects])
    if not isinstance(scores, list):
        scores = [scores]
    ranked = sorted(zip(objects, scores), key=lambda x: x[1], reverse=True)
    for obj, score in ranked:
        obj.metadata.rerank_score = float(score)
    return [obj for obj, _ in ranked]


# ---------------------------------------------------------------------------
# LLM helpers: call Google Gemini through its OpenAI-compatible endpoint.
# The API key is read from the GEMINI_API_KEY environment variable
# (never write the key directly in this file).
# ---------------------------------------------------------------------------
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_LLM_MODEL = "gemini-4-hydrogen"


def _gemini_chat(messages: List[Dict], top_p, temperature, max_tokens, model, api_key, **kwargs) -> Dict:
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise Exception("GEMINI_API_KEY is not set. Set it as an environment variable "
                        "and restart VS Code / the notebook kernel.")
    client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
    params = {"model": model, "messages": messages, "max_tokens": max_tokens, **kwargs}
    if top_p is not None:
        params["top_p"] = top_p
    if temperature is not None:
        params["temperature"] = temperature
    try:
        msg = client.chat.completions.create(**params).choices[0].message
    except Exception as e:
        raise Exception(f"Error while calling LLM: {e}")
    return {"role": msg.role, "content": msg.content}


def generate_with_single_input(prompt: str,
                               role: str = 'user',
                               top_p: float = None,
                               temperature: float = None,
                               max_tokens: int = 500,
                               model: str = DEFAULT_LLM_MODEL,
                               api_key: str = None,
                               **kwargs) -> Dict:
    """Ask the LLM one question. Returns {'role': 'assistant', 'content': '...'}."""
    return _gemini_chat([{"role": role, "content": prompt}],
                        top_p, temperature, max_tokens, model, api_key, **kwargs)


def generate_with_multiple_input(messages: List[Dict],
                                 top_p: float = None,
                                 temperature: float = None,
                                 max_tokens: int = 500,
                                 model: str = DEFAULT_LLM_MODEL,
                                 api_key: str = None,
                                 **kwargs) -> Dict:
    """Send a whole conversation (list of {'role', 'content'} dicts) to the LLM."""
    return _gemini_chat(messages, top_p, temperature, max_tokens, model, api_key, **kwargs)




def print_object_properties(obj: Union[dict, list]) -> None:
    t = ''
    if isinstance(obj, dict):
        for x,y in obj.items():
            if x == 'article_content':
                t += f'{x}: {y[:100]}...(truncated)\n'
            elif x == 'main_vector':
                t+= f'{x}: {y[:30]}...(truncated)\n'
            elif x == 'chunk':
                t+= f'{x}: {y[:100]}...(truncated)\n'

            else:
                t+= f'{x}: {y}\n'
    else:
        for l in obj:
            for x,y in l.items():
                if x == 'article_content':
                    t += f'{x}: {y[:100]}...(truncated)\n'
                elif x == 'main_vector':
                    t+= f'{x}: {y[:30]}...(truncated)\n'
                elif x == 'chunk':
                    t+= f'{x}: {y[:100]}...(truncated)\n'

                else:
                    t+= f'{x}: {y}\n'
            t += "\n\n"
        
    print(t)


def print_properties(item):
    print(
        json.dumps(
            item.properties,
            indent=2, sort_keys=True, default=str
        )
    )