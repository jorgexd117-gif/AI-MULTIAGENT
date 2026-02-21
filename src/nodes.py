"""Node implementations for the agent."""

import asyncio
import json
import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from src.ollama_runtime import ensure_ollama_ready
from src.thermal import get_thermal_regulator
from src.tools import execute_tool_action

load_dotenv()
load_dotenv(".env.local", override=True)
THERMAL = get_thermal_regulator()
THERMAL.start()

_OLLAMA_BACKOFF_UNTIL = 0.0
_OLLAMA_LAST_ERROR = ""


def _last_human_content(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content
    return ""


def _extract_section(messages: list[Any], tag: str) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and str(message.content).startswith(tag):
            return str(message.content).replace(tag, "", 1).strip()
    return ""


def _agent_config(state: dict[str, Any]) -> dict[str, Any]:
    config = state.get("agent_config", {})
    return config if isinstance(config, dict) else {}


def _state_text(state: dict[str, Any], key: str, default: str = "") -> str:
    config = _agent_config(state)
    value = config.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


def _state_bool(state: dict[str, Any], key: str, default: bool = False) -> bool:
    config = _agent_config(state)
    value = config.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _context_block(state: dict[str, Any]) -> str:
    project_context = str(state.get("project_context", "")).strip()
    memory_context = str(state.get("memory_context", "")).strip()
    parts: list[str] = []
    if project_context:
        parts.append(f"Contexto del proyecto:\n{project_context}")
    if memory_context:
        parts.append(f"Memoria relevante:\n{memory_context}")
    return "\n\n".join(parts)


def _is_local_backend_unavailable(text: str) -> bool:
    lowered = str(text).strip().lower()
    if not lowered:
        return False
    markers = (
        "no se pudo usar el backend gratis local",
        "ollama is still unavailable",
        "configura ollama local",
        "ollama warm-up active",
    )
    return any(marker in lowered for marker in markers)


def _friendly_provider_error(error: Any) -> str:
    raw = str(error).strip()
    if isinstance(error, httpx.TimeoutException):
        return (
            "Tiempo de espera agotado al consultar el proveedor de IA. "
            "Reduce carga o aumenta el timeout configurado."
        )
    if isinstance(error, httpx.TransportError):
        return "No se pudo conectar con el proveedor de IA configurado."
    if not raw:
        return f"sin detalle ({type(error).__name__})"

    compact = " ".join(raw.split())
    lowered = compact.lower()

    if "404" in lowered and "/api/generate" in lowered:
        return (
            "Endpoint no encontrado en Ollama (/api/generate). "
            "Verifica OLLAMA_BASE_URL y la version de Ollama."
        )
    if "404" in lowered and "/api/chat" in lowered:
        return (
            "Endpoint no encontrado en Ollama (/api/chat). "
            "Verifica OLLAMA_BASE_URL y la version de Ollama."
        )
    if "connection refused" in lowered or "all connection attempts failed" in lowered:
        return (
            "No se pudo conectar con Ollama local. "
            "Verifica que el servidor este activo en OLLAMA_BASE_URL."
        )

    marker = "For more information check:"
    idx = compact.find(marker)
    if idx >= 0:
        compact = compact[:idx].strip()
    return compact


def _ollama_options() -> dict[str, Any]:
    options: dict[str, Any] = {}

    num_predict = os.getenv("OLLAMA_NUM_PREDICT", "160").strip()
    if num_predict:
        try:
            options["num_predict"] = int(num_predict)
        except ValueError:
            pass

    temperature = os.getenv("OLLAMA_TEMPERATURE", "").strip()
    if temperature:
        try:
            options["temperature"] = float(temperature)
        except ValueError:
            pass

    num_ctx = os.getenv("OLLAMA_NUM_CTX", "").strip()
    if num_ctx:
        try:
            options["num_ctx"] = int(num_ctx)
        except ValueError:
            pass

    num_thread = os.getenv("OLLAMA_NUM_THREAD", "").strip()
    if num_thread:
        try:
            options["num_thread"] = int(num_thread)
        except ValueError:
            pass

    return options


async def _call_openai_compatible(
    *,
    api_key: str,
    model: str,
    user_prompt: str,
    system_prompt: str,
    base_url: str,
) -> str:
    snapshot = await THERMAL.throttle_if_needed()
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    timeout_s = THERMAL.request_timeout(base_timeout_s=60.0, level=snapshot.level)
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


async def _call_huggingface_chat(
    *,
    model: str,
    user_prompt: str,
    system_prompt: str,
) -> str:
    snapshot = await THERMAL.throttle_if_needed()
    base_url = os.getenv("HUGGINGFACE_BASE_URL", "https://router.huggingface.co/v1").rstrip("/")
    api_key = os.getenv("HUGGINGFACE_API_KEY", "").strip() or os.getenv("HF_TOKEN", "").strip()
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "temperature": float(os.getenv("HUGGINGFACE_TEMPERATURE", "0.2")),
        "max_tokens": int(os.getenv("HUGGINGFACE_MAX_TOKENS", "220")),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    base_timeout_s = float(os.getenv("HUGGINGFACE_CHAT_TIMEOUT_SECONDS", "80"))
    timeout_s = THERMAL.request_timeout(base_timeout_s=base_timeout_s, level=snapshot.level)
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        response = await client.post(url, headers=headers, json=payload)
        if response.status_code == 401 and not api_key:
            raise RuntimeError(
                "Hugging Face requiere token. Configura HUGGINGFACE_API_KEY o HF_TOKEN."
            )
        response.raise_for_status()

    data = response.json()
    choices = data.get("choices", [])
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Hugging Face devolvio respuesta sin choices.")
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    output = str(content).strip()
    if output:
        return output
    raise RuntimeError("Hugging Face devolvio contenido vacio.")


async def _call_ollama_chat(
    *,
    model: str,
    user_prompt: str,
    system_prompt: str,
    base_url: str,
) -> str:
    snapshot = await THERMAL.throttle_if_needed()
    root_url = base_url.rstrip("/")
    chat_url = f"{root_url}/api/chat"
    generate_url = f"{root_url}/api/generate"
    options = _ollama_options()

    chat_payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if options:
        chat_payload["options"] = options

    generate_payload = {
        "model": model,
        "stream": False,
        "system": system_prompt,
        "prompt": user_prompt,
    }
    if options:
        generate_payload["options"] = options

    base_timeout_s = float(os.getenv("OLLAMA_CHAT_TIMEOUT_SECONDS", "120"))
    timeout_s = THERMAL.request_timeout(base_timeout_s=base_timeout_s, level=snapshot.level)
    connect_timeout_s = max(1.0, min(8.0, timeout_s * 0.12))
    write_timeout_s = max(2.0, min(12.0, timeout_s * 0.2))
    timeout = httpx.Timeout(
        timeout=timeout_s,
        connect=connect_timeout_s,
        read=timeout_s,
        write=write_timeout_s,
        pool=connect_timeout_s,
    )

    retries = max(0, int(os.getenv("OLLAMA_CHAT_RETRIES", "2")))
    last_error: Exception | None = None
    response: httpx.Response | None = None

    missing_endpoints: set[str] = set()
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(retries + 1):
            for endpoint, url, payload in (
                ("chat", chat_url, chat_payload),
                ("generate", generate_url, generate_payload),
            ):
                try:
                    response = await client.post(url, json=payload)
                    if response.status_code == 404:
                        # Compatibility: some versions expose only one endpoint.
                        missing_endpoints.add(endpoint)
                        continue
                    missing_endpoints.discard(endpoint)
                    response.raise_for_status()
                    data = response.json()
                    content = data.get("message", {}).get("content", "")
                    if not content:
                        content = data.get("response", "")
                    out = str(content).strip()
                    if out:
                        return out
                    raise RuntimeError(f"Ollama {endpoint} returned empty content.")
                except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                    last_error = exc

            if attempt < retries:
                retry_pause = min(2.5, 0.35 * (attempt + 1) + snapshot.recommended_cooldown_s)
                await asyncio.sleep(retry_pause)

    if missing_endpoints == {"chat", "generate"}:
        raise RuntimeError(
            "Ollama respondio 404 en /api/chat y /api/generate. "
            "Verifica OLLAMA_BASE_URL o actualiza Ollama."
        )
    if last_error is not None:
        raise RuntimeError(
            "Ollama call failed after retries. Last error: "
            f"{_friendly_provider_error(last_error)}"
        )
    raise RuntimeError("Ollama call failed after retries without a detailed error.")


async def _resolve_ollama_model(*, requested_model: str, base_url: str) -> str:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        timeout_s = float(os.getenv("OLLAMA_TAGS_TIMEOUT_SECONDS", "4.0"))
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.get(url)
            response.raise_for_status()
        data = response.json()
    except Exception:
        return requested_model

    models = data.get("models", [])
    if not isinstance(models, list):
        return requested_model

    names: list[str] = []
    for item in models:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if name:
            names.append(name)

    if requested_model in names:
        return requested_model
    if names:
        return names[0]
    return requested_model


def _free_provider() -> str:
    return os.getenv("FREE_LLM_PROVIDER", "ollama").strip().lower()


def _local_rescue_enabled(state: dict[str, Any] | None = None) -> bool:
    if state:
        config = _agent_config(state)
        if "local_rescue_enabled" in config:
            return _state_bool(state, "local_rescue_enabled", True)
    return os.getenv("LOCAL_RESCUE_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _force_free_mode(state: dict[str, Any] | None = None) -> bool:
    if state and _state_bool(state, "force_free_llm", False):
        return True
    return os.getenv("FORCE_FREE_LLM", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _free_provider_help(provider: str | None = None) -> str:
    provider_name = (provider or _free_provider()).strip().lower()
    if provider_name == "openai_compatible":
        return (
            "Configura un servidor local OpenAI-compatible (LM Studio o vLLM) y define "
            "LOCAL_LLM_BASE_URL."
        )
    if provider_name == "huggingface":
        return (
            "Configura Hugging Face Inference con HUGGINGFACE_API_KEY (o HF_TOKEN), "
            "HUGGINGFACE_MODEL y HUGGINGFACE_BASE_URL."
        )
    return (
        "Configura Ollama local (sin cuenta): instala desde https://ollama.com/download, "
        "ejecuta 'ollama pull qwen2.5:latest' (opcional: 'ollama pull deepseek-r1:8b') y verifica que "
        "OLLAMA_BASE_URL apunte al servidor (default http://localhost:11434)."
    )


async def _call_free_oss_chat(
    *,
    model: str,
    user_prompt: str,
    system_prompt: str,
    provider: str | None = None,
) -> str:
    global _OLLAMA_BACKOFF_UNTIL
    global _OLLAMA_LAST_ERROR

    provider_name = (provider or _free_provider()).strip().lower()
    if provider_name == "openai_compatible":
        return await _call_openai_compatible(
            api_key=os.getenv("LOCAL_LLM_API_KEY", ""),
            model=model,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            base_url=os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:1234/v1"),
        )
    if provider_name == "huggingface":
        return await _call_huggingface_chat(
            model=model,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
        )
    if provider_name == "ollama":
        now = time.monotonic()
        if now < _OLLAMA_BACKOFF_UNTIL:
            remaining = max(0.0, _OLLAMA_BACKOFF_UNTIL - now)
            raise RuntimeError(
                f"Ollama warm-up active ({remaining:.1f}s remaining). Last error: {_OLLAMA_LAST_ERROR}"
            )

        ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        is_ready, detail = ensure_ollama_ready(base_url=ollama_base_url)
        if not is_ready:
            _OLLAMA_LAST_ERROR = detail
            backoff_s = float(os.getenv("OLLAMA_BACKOFF_SECONDS", "10"))
            _OLLAMA_BACKOFF_UNTIL = time.monotonic() + max(1.0, backoff_s)
            raise RuntimeError(detail)
        resolved_model = await _resolve_ollama_model(
            requested_model=model,
            base_url=ollama_base_url,
        )
        try:
            output = await _call_ollama_chat(
                model=resolved_model,
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                base_url=ollama_base_url,
            )
        except Exception as exc:
            _OLLAMA_LAST_ERROR = _friendly_provider_error(exc)
            backoff_s = float(os.getenv("OLLAMA_BACKOFF_SECONDS", "10"))
            _OLLAMA_BACKOFF_UNTIL = time.monotonic() + max(1.0, backoff_s)
            raise

        _OLLAMA_LAST_ERROR = ""
        _OLLAMA_BACKOFF_UNTIL = 0.0
        return output
    raise ValueError(
        "FREE_LLM_PROVIDER invalido. Usa 'ollama', 'openai_compatible' o 'huggingface'."
    )


async def _call_anthropic(*, api_key: str, model: str, user_prompt: str, system_prompt: str) -> str:
    snapshot = await THERMAL.throttle_if_needed()
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": 700,
        "temperature": 0.2,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    timeout_s = THERMAL.request_timeout(base_timeout_s=60.0, level=snapshot.level)
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()
    data = response.json()
    content = data.get("content", [])
    text_parts = [chunk.get("text", "") for chunk in content if chunk.get("type") == "text"]
    return "\n".join(text_parts).strip()


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                chunk = text[start : index + 1]
                try:
                    loaded = json.loads(chunk)
                    if isinstance(loaded, dict):
                        return loaded
                except json.JSONDecodeError:
                    return None
    return None


async def openai_thought_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    OpenAI stage: produce a visible reasoning summary.
    
    Args:
        state: The current state containing messages
        
    Returns:
        Updated state with OpenAI summary message
    """
    messages = state.get("messages", [])
    user_prompt = _last_human_content(messages)
    if not user_prompt:
        return {"messages": [AIMessage(content="[OpenAI pensamiento resumido]\nNo user prompt found.")]}

    api_key = os.getenv("OPENAI_API_KEY", "")
    model = _state_text(state, "thought_cloud_model", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    free_model = _state_text(state, "thought_model", os.getenv("FREE_THOUGHT_MODEL", "qwen2.5:7b"))
    free_provider = _state_text(state, "free_provider", _free_provider())
    context_block = _context_block(state)

    system_prompt = _state_text(
        state,
        "thought_system_prompt",
        (
        "Eres un analista. Responde con un resumen corto de razonamiento para ayudar a otro "
        "modelo a tomar decisiones. No reveles cadena de pensamiento extensa; entrega solo "
        "puntos concretos y accionables."
        ),
    )
    user_payload = (
        (f"{context_block}\n\n" if context_block else "")
        + 
        f"Consulta del usuario:\n{user_prompt}\n\n"
        "Devuelve 4-6 bullets con: objetivo, supuestos, riesgos, información faltante y siguiente paso. "
        "Limite: 140 palabras."
    )

    if api_key and not _force_free_mode(state):
        try:
            result = await _call_openai_compatible(
                api_key=api_key,
                model=model,
                user_prompt=user_payload,
                system_prompt=system_prompt,
                base_url=base_url,
            )
        except Exception as exc:
            result = f"Error llamando OpenAI: {exc}"
    else:
        try:
            result = await _call_free_oss_chat(
                model=free_model,
                user_prompt=user_payload,
                system_prompt=system_prompt,
                provider=free_provider,
            )
        except Exception as exc:
            result = (
                "No se pudo usar el backend gratis local para esta etapa. "
                f"{_free_provider_help(free_provider)} Error: {_friendly_provider_error(exc)}"
            )

    return {"messages": [AIMessage(content=f"[OpenAI pensamiento resumido]\n{result}")]}


async def anthropic_review_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Anthropic stage: review and challenge the OpenAI summary.
    
    Args:
        state: The current state
        
    Returns:
        Updated state with Anthropic summary message
    """
    messages = state.get("messages", [])
    user_prompt = _last_human_content(messages)
    openai_summary = _extract_section(messages, "[OpenAI pensamiento resumido]")

    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    model = _state_text(
        state, "review_cloud_model", os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    )
    free_model = _state_text(state, "review_model", os.getenv("FREE_REVIEW_MODEL", "qwen2.5:7b"))
    free_provider = _state_text(state, "free_provider", _free_provider())
    context_block = _context_block(state)

    system_prompt = _state_text(
        state,
        "review_system_prompt",
        (
        "Eres un verificador crítico. Tu salida será visible para el usuario y otro modelo. "
        "Entrega observaciones breves, verificables y accionables."
        ),
    )
    user_payload = (
        (f"{context_block}\n\n" if context_block else "")
        +
        f"Consulta original:\n{user_prompt}\n\n"
        f"Resumen de OpenAI:\n{openai_summary}\n\n"
        "Contrasta el análisis en 4-6 bullets: qué mantienes, qué corregirías, riesgos y prioridad. "
        "Limite: 140 palabras."
    )

    if _is_local_backend_unavailable(openai_summary):
        summary = (
            "Se omite llamada de contraste para reducir carga termica porque el backend local "
            "reporto indisponibilidad en la etapa previa."
        )
        return {"messages": [AIMessage(content=f"[Anthropic contraste]\n{summary}")]}

    if api_key and not _force_free_mode(state):
        try:
            result = await _call_anthropic(
                api_key=api_key,
                model=model,
                user_prompt=user_payload,
                system_prompt=system_prompt,
            )
        except Exception as exc:
            result = f"Error llamando Anthropic: {exc}"
    else:
        try:
            result = await _call_free_oss_chat(
                model=free_model,
                user_prompt=user_payload,
                system_prompt=system_prompt,
                provider=free_provider,
            )
        except Exception as exc:
            result = (
                "No se pudo usar el backend gratis local para esta etapa. "
                f"{_free_provider_help(free_provider)} Error: {_friendly_provider_error(exc)}"
            )

    return {"messages": [AIMessage(content=f"[Anthropic contraste]\n{result}")]}


async def deepseek_action_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    DeepSeek stage: produce final answer and execute requested local actions.

    Args:
        state: The current state

    Returns:
        Updated state with execution report message
    """
    messages = state.get("messages", [])
    user_prompt = _last_human_content(messages)
    openai_summary = _extract_section(messages, "[OpenAI pensamiento resumido]")
    anthropic_summary = _extract_section(messages, "[Anthropic contraste]")

    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    model = _state_text(state, "action_cloud_model", os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    free_model = _state_text(state, "action_model", os.getenv("FREE_ACTION_MODEL", "deepseek-r1:8b"))
    free_provider = _state_text(state, "free_provider", _free_provider())
    context_block = _context_block(state)

    system_prompt = _state_text(
        state,
        "action_system_prompt",
        (
        "Eres un agente ejecutor. Debes integrar dos análisis y devolver JSON estricto con "
        "respuesta final y acciones locales opcionales."
        ),
    )
    user_payload = (
        (f"{context_block}\n\n" if context_block else "")
        +
        f"Consulta original:\n{user_prompt}\n\n"
        f"Análisis OpenAI:\n{openai_summary}\n\n"
        f"Análisis Anthropic:\n{anthropic_summary}\n\n"
        "Herramientas locales disponibles:\n"
        "- calculator (input: expresion matematica)\n"
        "- get_current_info (input: opcional, ignorado)\n\n"
        "Responde SOLO con JSON:\n"
        "{\n"
        '  "final_response": "texto para el usuario",\n'
        '  "actions": [{"tool": "calculator", "input": "2+2"}],\n'
        '  "action_notes": "opcional"\n'
        "}"
    )

    if _is_local_backend_unavailable(openai_summary) or _is_local_backend_unavailable(
        anthropic_summary
    ):
        if _local_rescue_enabled(state):
            try:
                rescue_prompt = (
                    (f"{context_block}\n\n" if context_block else "")
                    + f"Solicitud del usuario:\n{user_prompt}\n\n"
                    "Responde de forma clara y accionable para operar el sistema. Limite: 120 palabras."
                )
                rescue = await _call_free_oss_chat(
                    model=free_model,
                    user_prompt=rescue_prompt,
                    system_prompt=(
                        "Eres un asistente local de respaldo. Responde de forma concreta, "
                        "sin inventar estados del sistema."
                    ),
                    provider=free_provider,
                )
                rescue_text = str(rescue).strip()
                if rescue_text:
                    report = "\n\n".join(
                        [
                            "[DeepSeek ejecución]",
                            f"Respuesta final:\n{rescue_text}",
                            (
                                "Notas:\nModo rescate local activado. Se continuo con una sola "
                                "llamada para mantener la operacion del asistente."
                            ),
                        ]
                    )
                    return {"messages": [AIMessage(content=report)]}
            except Exception:
                pass

        final_response = (
            openai_summary if _is_local_backend_unavailable(openai_summary) else anthropic_summary
        )
        report = "\n\n".join(
            [
                "[DeepSeek ejecución]",
                f"Respuesta final:\n{final_response}",
                (
                    "Notas:\nSe omitieron llamadas adicionales para mantener respuesta fluida "
                    "y evitar sobrecarga cuando el backend local no esta disponible."
                ),
            ]
        )
        return {"messages": [AIMessage(content=report)]}

    if api_key and not _force_free_mode(state):
        try:
            raw = await _call_openai_compatible(
                api_key=api_key,
                model=model,
                user_prompt=user_payload,
                system_prompt=system_prompt,
                base_url=base_url,
            )
        except Exception as exc:
            raw = json.dumps(
                {"final_response": f"Error llamando DeepSeek: {exc}", "actions": []}
            )
    else:
        try:
            raw = await _call_free_oss_chat(
                model=free_model,
                user_prompt=user_payload,
                system_prompt=system_prompt,
                provider=free_provider,
            )
        except Exception as exc:
            raw = json.dumps(
                {
                    "final_response": (
                        "No se pudo usar el backend gratis local para la etapa final. "
                        f"{_free_provider_help(free_provider)} Error: {_friendly_provider_error(exc)}"
                    ),
                    "actions": [],
                }
            )

    parsed = _extract_first_json_object(raw) or {"final_response": raw, "actions": []}
    final_response = str(parsed.get("final_response", "")).strip() or "No response."
    actions = parsed.get("actions", [])
    action_notes = str(parsed.get("action_notes", "")).strip()

    execution_lines: list[str] = []
    if isinstance(actions, list):
        for action in actions:
            if not isinstance(action, dict):
                continue
            tool_name = str(action.get("tool", "")).strip()
            tool_input = action.get("input", "")
            result = execute_tool_action(tool_name, tool_input)
            execution_lines.append(f"- {tool_name}({tool_input}) -> {result}")

    report_parts = [
        "[DeepSeek ejecución]",
        f"Respuesta final:\n{final_response}",
    ]
    if execution_lines:
        report_parts.append("Acciones ejecutadas:\n" + "\n".join(execution_lines))
    if action_notes:
        report_parts.append(f"Notas:\n{action_notes}")

    return {"messages": [AIMessage(content="\n\n".join(report_parts))]}
