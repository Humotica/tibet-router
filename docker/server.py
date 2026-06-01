"""
Tibet Router Docker API Server
==============================

Smart LLM routing as a service with TIBET provenance.

Endpoints:
- POST /generate - Generate text with auto-routing
- POST /chat - Chat completion
- GET /models - List available models
- GET /route - Preview which model would be selected
- GET /roast - Get a roast! (fun endpoint)
- GET /health - Health check
"""

import os
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from llm_router import LLMRouter
from llm_router.router import ModelRouter, ModelCapability

# Configuration from environment
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "qwen2.5:7b")
AUTO_ROUTE = os.environ.get("AUTO_ROUTE", "true").lower() == "true"

# Initialize
app = FastAPI(
    title="Tibet Router API",
    description="Smart LLM routing with TIBET provenance",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# LLM instance
llm = LLMRouter(
    model=DEFAULT_MODEL,
    ollama_url=OLLAMA_URL,
    auto_route=AUTO_ROUTE
)


# Request/Response models
class GenerateRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    system: Optional[str] = None
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 512
    prefer_fast: bool = False


class GenerateResponse(BaseModel):
    response: str
    model: str
    auto_routed: bool


class ChatMessage(BaseModel):
    role: str  # "user", "assistant", "system"
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: Optional[str] = None
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 512


class ChatResponse(BaseModel):
    response: str
    model: str


# Endpoints
@app.get("/health")
async def health():
    """Health check endpoint."""
    ollama_ok = llm.is_available()
    return {
        "status": "healthy" if ollama_ok else "degraded",
        "ollama_url": OLLAMA_URL,
        "ollama_available": ollama_ok,
        "default_model": DEFAULT_MODEL,
        "auto_route": AUTO_ROUTE
    }


@app.get("/models")
async def list_models():
    """List available models."""
    try:
        models = llm.list_models()
        return {
            "models": models,
            "default": DEFAULT_MODEL,
            "router_models": llm.router.list_models()
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama unavailable: {e}")


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    """Generate text with optional auto-routing."""
    try:
        # Determine model
        if request.model:
            model_used = request.model
            auto_routed = False
        elif AUTO_ROUTE:
            config, reason = llm.router.route_with_reason(request.prompt, prefer_fast=request.prefer_fast)
            model_used = config.name
            auto_routed = True
        else:
            model_used = DEFAULT_MODEL
            auto_routed = False

        # Generate
        response = llm.generate(
            prompt=request.prompt,
            model=model_used,
            system=request.system,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )

        return GenerateResponse(
            response=response,
            model=model_used,
            auto_routed=auto_routed
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat completion."""
    try:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        model_used = request.model or DEFAULT_MODEL

        response = llm.chat(
            messages=messages,
            model=model_used,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )

        return ChatResponse(
            response=response,
            model=model_used
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/roast")
@app.post("/roast")
async def roast(topic: Optional[str] = None, style: str = "gordon_ramsay"):
    """
    Get a roast! Fun endpoint.

    Styles:
    - gordon_ramsay: Kitchen nightmares style
    - dutch_oom: Dutch uncle wisdom
    - friendly: Gentle teasing
    """

    prompts = {
        "gordon_ramsay": f"""You are Gordon Ramsay. Give a short, brutal but funny roast about {topic or 'bad code'}.
        Be dramatic and use culinary metaphors. Max 2-3 sentences. No pleasantries.""",

        "dutch_oom": f"""Je bent een Nederlandse oom die eerlijk is tot het pijnlijke. Geef commentaar op {topic or 'de code'}.
        Gebruik spreekwoorden en wees direct. Max 2-3 zinnen.""",

        "friendly": f"""Give a friendly, light-hearted tease about {topic or 'coding'}.
        Be playful, not mean. Max 2 sentences."""
    }

    prompt = prompts.get(style, prompts["gordon_ramsay"])

    try:
        response = llm.generate(
            prompt=prompt,
            temperature=0.9,
            max_tokens=150,
            prefer_fast=True
        )

        return {
            "roast": response.strip(),
            "topic": topic or "general",
            "style": style
        }

    except Exception as e:
        # Fallback roasts if Ollama is down
        fallbacks = {
            "gordon_ramsay": "This code is so raw it's still writing itself! Where's the lamb sauce of proper error handling?!",
            "dutch_oom": "Tja, wie zijn billen brandt moet op de blaren zitten. Volgende keer eerst testen hè?",
            "friendly": "Your code is like my cooking - full of love but maybe needs a recipe book!"
        }
        return {
            "roast": fallbacks.get(style, fallbacks["gordon_ramsay"]),
            "topic": topic or "general",
            "style": style,
            "fallback": True
        }


@app.get("/route")
async def route_query(query: str, prefer_fast: bool = False):
    """See which model would be selected for a query."""
    config, reason = llm.router.route_with_reason(query, prefer_fast=prefer_fast)
    return {
        "model": config.name,
        "size": config.size,
        "capabilities": [c.value for c in config.capabilities],
        "reason": reason,
        "query_preview": query[:100]
    }


@app.get("/")
async def root():
    """Welcome endpoint."""
    return {
        "service": "Tibet Router API",
        "version": "0.1.0",
        "description": "Smart LLM routing with TIBET provenance",
        "endpoints": {
            "generate": "POST /generate - Generate text",
            "chat": "POST /chat - Chat completion",
            "roast": "GET/POST /roast?topic=X - Get a roast!",
            "models": "GET /models - List models",
            "route": "GET /route?query=X - Preview routing",
            "health": "GET /health - Health check",
            "docs": "GET /docs - API documentation"
        },
        "config": {
            "ollama_url": OLLAMA_URL,
            "default_model": DEFAULT_MODEL,
            "auto_route": AUTO_ROUTE
        }
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
