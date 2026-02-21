"""HTTP API for the LangGraph multi-agent control layer."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.multi_agent import MultiAgentCoordinator
from src.persistence import AgentDatabase, AgentProfileRecord, ConversationRecord, MemoryRecord, ProjectRecord
from src.process_orchestrator import ProcessOrchestrator

load_dotenv()
load_dotenv(".env.local", override=True)


def _project_to_dict(project: ProjectRecord) -> dict[str, Any]:
    return {
        "id": project.id,
        "name": project.name,
        "root_path": project.root_path,
        "description": project.description,
        "created_at": project.created_at,
    }


def _profile_to_dict(profile: AgentProfileRecord) -> dict[str, Any]:
    return {
        "id": profile.id,
        "agent_key": profile.agent_key,
        "display_name": profile.display_name,
        "role": profile.role,
        "system_prompt": profile.system_prompt,
        "model_name": profile.model_name,
        "is_enabled": profile.is_enabled,
        "created_at": profile.created_at,
        "updated_at": profile.updated_at,
    }


def _memory_to_dict(item: MemoryRecord) -> dict[str, Any]:
    try:
        metadata = json.loads(item.metadata_json)
        if not isinstance(metadata, dict):
            metadata = {}
    except json.JSONDecodeError:
        metadata = {}
    return {
        "id": item.id,
        "project_id": item.project_id,
        "memory_type": item.memory_type,
        "content": item.content,
        "metadata": metadata,
        "relevance": item.relevance,
        "created_at": item.created_at,
    }


def _conversation_to_dict(item: ConversationRecord) -> dict[str, Any]:
    try:
        trace = json.loads(item.trace_json)
        if not isinstance(trace, dict):
            trace = {}
    except json.JSONDecodeError:
        trace = {}
    return {
        "id": item.id,
        "project_id": item.project_id,
        "user_input": item.user_input,
        "assistant_output": item.assistant_output,
        "trace": trace,
        "created_at": item.created_at,
    }


def _fetch_ollama_models() -> list[str]:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    url = f"{base_url}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            payload = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, ValueError):
        return []
    except Exception:
        return []

    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError:
        return []

    models = decoded.get("models")
    if not isinstance(models, list):
        return []

    output: list[str] = []
    for model in models:
        if not isinstance(model, dict):
            continue
        name = str(model.get("name", "")).strip()
        if name:
            output.append(name)
    return output


def _build_available_models(database: AgentDatabase) -> list[str]:
    discovered: set[str] = set()
    for env_key in (
        "FREE_THOUGHT_MODEL",
        "FREE_REVIEW_MODEL",
        "FREE_ACTION_MODEL",
        "OPENAI_MODEL",
        "ANTHROPIC_MODEL",
        "DEEPSEEK_MODEL",
        "HUGGINGFACE_MODEL",
    ):
        value = os.getenv(env_key, "").strip()
        if value:
            discovered.add(value)

    for profile in database.get_agent_profiles().values():
        model_name = profile.model_name.strip()
        if model_name:
            discovered.add(model_name)

    for model in _fetch_ollama_models():
        discovered.add(model)

    return sorted(discovered, key=str.lower)


class AppState:
    """Runtime state for API resources."""

    def __init__(self) -> None:
        db_path = Path(os.getenv("AGENT_DB_PATH", "data/agent_memory.db"))
        self.database = AgentDatabase(db_path=db_path)
        self.coordinator = MultiAgentCoordinator(self.database)
        self.orchestrator = ProcessOrchestrator(self.database, self.coordinator)

    def close(self) -> None:
        self.database.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _app.state.runtime = AppState()
    try:
        yield
    finally:
        _app.state.runtime.close()


app = FastAPI(
    title="LangGraph Agent API",
    version="0.1.0",
    description="API facade for projects, profiles, memory, and multi-agent execution.",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
    if origin.strip()
]
allow_all_origins = "*" in cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ["*"],
    # Browsers reject credentials for wildcard origins.
    allow_credentials=not allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _runtime() -> AppState:
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=500, detail="Runtime is not initialized.")
    return runtime


class HealthResponse(BaseModel):
    status: str
    db_path: str
    db_backend: str
    db_notice: str | None = None


class ApiRootResponse(BaseModel):
    status: str
    message: str
    health_url: str
    docs_url: str
    endpoints: list[str]


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    root_path: str = Field(min_length=1, max_length=1024)
    description: str = Field(default="", max_length=4000)


class ProjectResponse(BaseModel):
    id: int
    name: str
    root_path: str
    description: str
    created_at: str


class ProfileResponse(BaseModel):
    id: int
    agent_key: str
    display_name: str
    role: str
    system_prompt: str
    model_name: str
    is_enabled: bool
    created_at: str
    updated_at: str


class ProfileUpdateRequest(BaseModel):
    system_prompt: str | None = Field(default=None, max_length=12000)
    model_name: str | None = Field(default=None, max_length=200)
    is_enabled: bool | None = None


class ProfileCreateRequest(BaseModel):
    agent_key: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    display_name: str = Field(min_length=2, max_length=120)
    role: str = Field(min_length=2, max_length=120)
    system_prompt: str = Field(min_length=1, max_length=12000)
    model_name: str = Field(min_length=1, max_length=200)
    is_enabled: bool = True


class AgentRunRequest(BaseModel):
    user_prompt: str = Field(min_length=1, max_length=12000)
    project_id: int | None = None


class AgentRunResponse(BaseModel):
    sections: dict[str, str]
    final_output: str


class AssistantChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    project_id: int | None = None


class AssistantChatResponse(BaseModel):
    reply: str
    source: str
    project_id: int | None
    sections: dict[str, str]
    machine_translation: dict[str, Any]


class CommandRunRequest(BaseModel):
    command_text: str = Field(min_length=1, max_length=2000)
    project_id: int | None = None
    timeout_seconds: int = Field(default=120, ge=1, le=900)


class CommandRunResponse(BaseModel):
    return_code: int
    output: str


class OrchestratorWorkflowResponse(BaseModel):
    workflow_id: str
    name: str
    description: str
    steps: list[str]


class OrchestratorStepResponse(BaseModel):
    step: str
    status: str
    detail: str
    duration_ms: int


class OrchestratorRunRequest(BaseModel):
    workflow_id: str = Field(min_length=1, max_length=100)
    project_id: int | None = None
    user_prompt: str = Field(default="", max_length=12000)


class OrchestratorRunResponse(BaseModel):
    workflow_id: str
    status: str
    summary: str
    steps: list[OrchestratorStepResponse]
    output: dict[str, Any]


class TeamRunRequest(BaseModel):
    user_prompt: str = Field(min_length=1, max_length=12000)
    project_id: int | None = None
    agent_keys: list[str] = Field(default_factory=list)


class TeamRunStepResponse(BaseModel):
    agent_key: str
    display_name: str
    role: str
    model_name: str
    status: str
    output: str


class TeamRunResponse(BaseModel):
    project_id: int | None
    user_prompt: str
    final_output: str
    steps: list[TeamRunStepResponse]


class MemoryResponse(BaseModel):
    id: int
    project_id: int | None
    memory_type: str
    content: str
    metadata: dict[str, Any]
    relevance: float
    created_at: str


class ConversationResponse(BaseModel):
    id: int
    project_id: int | None
    user_input: str
    assistant_output: str
    trace: dict[str, Any]
    created_at: str


class AvailableModelsResponse(BaseModel):
    models: list[str]


# Weather tool models and cache
class WeatherResponse(BaseModel):
    city: str = Field(min_length=1, max_length=64)
    temperature_c: float
    units: Literal["C"] = "C"
    condition: str = Field(min_length=1, max_length=60)
    source: Literal["cache", "api"] = "api"

_WEATHER_CACHE: dict[str, tuple[float, WeatherResponse]] = {}
WEATHER_TTL_SECONDS = int(os.getenv("WEATHER_TTL_SECONDS", "300"))


async def _fetch_weather(city: str) -> WeatherResponse:
    """Fetch current weather for a city. Placeholder for real API integration."""
    normalized = city.strip()
    # TODO: Integrate with a real provider via httpx.AsyncClient using env credentials.
    # Deterministic stub for now
    condition = "Sunny"
    temp_c = 22.0
    return WeatherResponse(city=normalized, temperature_c=temp_c, condition=condition, units="C", source="api")


@app.get(
    "/tools/weather",
    response_model=WeatherResponse,
    summary="Obtiene el clima actual por ciudad",
    tags=["tools"],
)
async def tools_weather(
    city: str = Query(..., min_length=1, max_length=64, pattern=r"^[A-Za-zÀ-ÿ .'-]+$")
) -> WeatherResponse:
    key = city.strip().lower()
    if not key:
        raise HTTPException(status_code=400, detail="City must not be empty")

    now = time.time()
    cached = _WEATHER_CACHE.get(key)
    if cached and cached[0] > now:
        data = cached[1]
        # Return a copy with source annotated as cache
        return WeatherResponse(**data.dict(exclude={"source"}), source="cache")

    try:
        data = await _fetch_weather(city)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Weather provider unavailable") from exc

    _WEATHER_CACHE[key] = (now + WEATHER_TTL_SECONDS, data)
    return data


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    runtime = _runtime()
    return HealthResponse(
        status="ok",
        db_path=str(runtime.database.db_path),
        db_backend=str(runtime.database.backend),
        db_notice=runtime.database.mongo_init_error,
    )


@app.get("/", response_model=ApiRootResponse)
async def api_root() -> ApiRootResponse:
    return ApiRootResponse(
        status="ok",
        message="LangGraph Agent API running.",
        health_url="/health",
        docs_url="/docs",
        endpoints=[
            "/health",
            "/projects",
            "/profiles",
            "/profiles (POST create)",
            "/agent/run",
            "/agents/team/run",
            "/assistant/chat",
            "/commands/run",
            "/orchestrator/workflows",
            "/orchestrator/run",
            "/memories",
            "/conversations",
            "/models/available",
            "/tools/weather",
        ],
    )


@app.get("/projects", response_model=list[ProjectResponse])
async def list_projects() -> list[ProjectResponse]:
    runtime = _runtime()
    projects = runtime.coordinator.list_projects()
    return [ProjectResponse(**_project_to_dict(item)) for item in projects]


@app.post("/projects", response_model=ProjectResponse)
async def create_or_update_project(payload: ProjectCreateRequest) -> ProjectResponse:
    runtime = _runtime()
    try:
        record = runtime.coordinator.ensure_project(
            name=payload.name,
            root_path=payload.root_path,
            description=payload.description,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ProjectResponse(**_project_to_dict(record))


@app.get("/profiles", response_model=list[ProfileResponse])
async def list_profiles() -> list[ProfileResponse]:
    runtime = _runtime()
    profiles = runtime.coordinator.get_profiles().values()
    return [ProfileResponse(**_profile_to_dict(item)) for item in profiles]


@app.post("/profiles", response_model=ProfileResponse)
async def create_profile(payload: ProfileCreateRequest) -> ProfileResponse:
    runtime = _runtime()
    try:
        profile = runtime.coordinator.create_profile(
            agent_key=payload.agent_key,
            display_name=payload.display_name,
            role=payload.role,
            system_prompt=payload.system_prompt,
            model_name=payload.model_name,
            is_enabled=payload.is_enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ProfileResponse(**_profile_to_dict(profile))


@app.patch("/profiles/{agent_key}", response_model=ProfileResponse)
async def update_profile(agent_key: str, payload: ProfileUpdateRequest) -> ProfileResponse:
    runtime = _runtime()
    profiles = runtime.coordinator.get_profiles()
    if agent_key not in profiles:
        raise HTTPException(status_code=404, detail=f"Unknown agent key: {agent_key}")

    runtime.coordinator.update_profile(
        agent_key=agent_key,
        system_prompt=payload.system_prompt,
        model_name=payload.model_name,
        is_enabled=payload.is_enabled,
    )

    updated = runtime.coordinator.get_profiles().get(agent_key)
    if updated is None:
        raise HTTPException(status_code=500, detail="Profile update failed.")
    return ProfileResponse(**_profile_to_dict(updated))


@app.post("/agent/run", response_model=AgentRunResponse)
async def run_agent(payload: AgentRunRequest) -> AgentRunResponse:
    runtime = _runtime()
    result = await runtime.coordinator.run_agent(
        project_id=payload.project_id,
        user_prompt=payload.user_prompt,
    )
    return AgentRunResponse(sections=result.sections, final_output=result.final_output)


@app.post("/assistant/chat", response_model=AssistantChatResponse)
async def assistant_chat(payload: AssistantChatRequest) -> AssistantChatResponse:
    runtime = _runtime()
    result = await runtime.coordinator.assistant_turn(
        project_id=payload.project_id,
        user_prompt=payload.message,
    )
    return AssistantChatResponse(
        reply=result.reply,
        source=result.source,
        project_id=result.project_id,
        sections=result.sections,
        machine_translation=result.machine_translation,
    )


@app.post("/agents/team/run", response_model=TeamRunResponse)
async def run_agent_team(payload: TeamRunRequest) -> TeamRunResponse:
    runtime = _runtime()
    try:
        result = await runtime.coordinator.run_custom_team(
            project_id=payload.project_id,
            user_prompt=payload.user_prompt,
            agent_keys=payload.agent_keys,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TeamRunResponse(
        project_id=result.project_id,
        user_prompt=result.user_prompt,
        final_output=result.final_output,
        steps=[
            TeamRunStepResponse(
                agent_key=item.agent_key,
                display_name=item.display_name,
                role=item.role,
                model_name=item.model_name,
                status=item.status,
                output=item.output,
            )
            for item in result.steps
        ],
    )


@app.post("/commands/run", response_model=CommandRunResponse)
async def run_command(payload: CommandRunRequest) -> CommandRunResponse:
    runtime = _runtime()
    code, output = runtime.coordinator.execute_project_command(
        project_id=payload.project_id,
        command_text=payload.command_text,
        timeout_seconds=payload.timeout_seconds,
    )
    return CommandRunResponse(return_code=code, output=output)


@app.get("/orchestrator/workflows", response_model=list[OrchestratorWorkflowResponse])
async def orchestrator_workflows() -> list[OrchestratorWorkflowResponse]:
    runtime = _runtime()
    workflows = runtime.orchestrator.list_workflows()
    return [
        OrchestratorWorkflowResponse(
            workflow_id=item.workflow_id,
            name=item.name,
            description=item.description,
            steps=item.steps,
        )
        for item in workflows
    ]


@app.post("/orchestrator/run", response_model=OrchestratorRunResponse)
async def orchestrator_run(payload: OrchestratorRunRequest) -> OrchestratorRunResponse:
    runtime = _runtime()
    try:
        result = await runtime.orchestrator.run_workflow(
            workflow_id=payload.workflow_id,
            project_id=payload.project_id,
            user_prompt=payload.user_prompt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return OrchestratorRunResponse(
        workflow_id=result.workflow_id,
        status=result.status,
        summary=result.summary,
        steps=[
            OrchestratorStepResponse(
                step=step.step,
                status=step.status,
                detail=step.detail,
                duration_ms=step.duration_ms,
            )
            for step in result.steps
        ],
        output=result.output,
    )


@app.get("/memories", response_model=list[MemoryResponse])
async def recent_memories(project_id: int | None = None, limit: int = 20) -> list[MemoryResponse]:
    runtime = _runtime()
    clamped_limit = max(1, min(limit, 200))
    memories = runtime.database.recent_memories(project_id=project_id, limit=clamped_limit)
    return [MemoryResponse(**_memory_to_dict(item)) for item in memories]


@app.get("/conversations", response_model=list[ConversationResponse])
async def recent_conversations(
    project_id: int | None = None,
    limit: int = 20,
) -> list[ConversationResponse]:
    runtime = _runtime()
    clamped_limit = max(1, min(limit, 200))
    conversations = runtime.database.recent_conversations(
        project_id=project_id,
        limit=clamped_limit,
    )
    return [ConversationResponse(**_conversation_to_dict(item)) for item in conversations]


@app.get("/models/available", response_model=AvailableModelsResponse)
async def available_models() -> AvailableModelsResponse:
    runtime = _runtime()
    return AvailableModelsResponse(models=_build_available_models(runtime.database))
