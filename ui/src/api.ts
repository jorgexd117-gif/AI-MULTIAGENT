import type {
  AgentRunResponse,
  AssistantChatResponse,
  AvailableModelsResponse,
  HealthResponse,
  MemoryRecord,
  OrchestratorRunResponse,
  OrchestratorWorkflow,
  Profile,
  Project,
  TeamRunResponse,
} from "./types";

const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ||
  "http://127.0.0.1:8000";
const API_FALLBACK_URL = buildFallbackApiBaseUrl(API_BASE_URL);
let LAST_SUCCESSFUL_API_BASE_URL = API_BASE_URL;

function buildFallbackApiBaseUrl(baseUrl: string): string | null {
  try {
    const url = new URL(baseUrl);
    if (url.hostname === "localhost") {
      url.hostname = "127.0.0.1";
      return url.toString().replace(/\/$/, "");
    }
    if (url.hostname === "127.0.0.1") {
      url.hostname = "localhost";
      return url.toString().replace(/\/$/, "");
    }
    return null;
  } catch {
    return null;
  }
}

function apiCandidates(): string[] {
  const candidates = [API_BASE_URL];
  if (API_FALLBACK_URL && API_FALLBACK_URL !== API_BASE_URL) {
    candidates.push(API_FALLBACK_URL);
  }
  return candidates;
}

function friendlyApiError(status: number, path: string, body: string): string {
  if (status === 404) {
    return (
      `Endpoint no encontrado (${path}). ` +
      `Verifica que la API esté corriendo en ${API_BASE_URL} y que el backend esté actualizado.`
    );
  }
  if (status >= 500) {
    return `Error interno del backend (${status}). Intenta de nuevo en unos segundos.`;
  }
  return `Error API ${status} en ${path}: ${body || "sin detalle"}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  for (const baseUrl of apiCandidates()) {
    let response: Response;
    try {
      response = await fetch(`${baseUrl}${path}`, {
        headers: {
          "Content-Type": "application/json",
          ...(init?.headers || {}),
        },
        ...init,
      });
    } catch {
      continue;
    }

    if (!response.ok) {
      const body = (await response.text()).slice(0, 280);
      throw new Error(friendlyApiError(response.status, path, body));
    }

    LAST_SUCCESSFUL_API_BASE_URL = baseUrl;
    return (await response.json()) as T;
  }
  const fallbackNote = API_FALLBACK_URL ? ` (fallback: ${API_FALLBACK_URL})` : "";
  throw new Error(
    `No se pudo conectar con la API en ${API_BASE_URL}${fallbackNote}. ` +
      "Confirma que el backend esté encendido."
  );
}

export function getApiBaseUrl(): string {
  return API_BASE_URL;
}

export function getResolvedApiBaseUrl(): string {
  return LAST_SUCCESSFUL_API_BASE_URL;
}

export function health(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function listProjects(): Promise<Project[]> {
  return requestJson<Project[]>("/projects");
}

export function upsertProject(payload: {
  name: string;
  root_path: string;
  description: string;
}): Promise<Project> {
  return requestJson<Project>("/projects", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listProfiles(): Promise<Profile[]> {
  return requestJson<Profile[]>("/profiles");
}

export function updateProfile(
  agentKey: string,
  payload: {
    system_prompt?: string;
    model_name?: string;
    is_enabled?: boolean;
  }
): Promise<Profile> {
  return requestJson<Profile>(`/profiles/${agentKey}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function createProfile(payload: {
  agent_key: string;
  display_name: string;
  role: string;
  system_prompt: string;
  model_name: string;
  is_enabled?: boolean;
}): Promise<Profile> {
  return requestJson<Profile>("/profiles", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runAgent(payload: {
  user_prompt: string;
  project_id: number | null;
}): Promise<AgentRunResponse> {
  return requestJson<AgentRunResponse>("/agent/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function assistantChat(payload: {
  message: string;
  project_id: number | null;
}): Promise<AssistantChatResponse> {
  return requestJson<AssistantChatResponse>("/assistant/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listMemories(params: {
  project_id: number | null;
  limit?: number;
}): Promise<MemoryRecord[]> {
  const query = new URLSearchParams();
  if (params.project_id !== null) {
    query.set("project_id", String(params.project_id));
  }
  query.set("limit", String(params.limit ?? 20));
  return requestJson<MemoryRecord[]>(`/memories?${query.toString()}`);
}

export function availableModels(): Promise<AvailableModelsResponse> {
  return requestJson<AvailableModelsResponse>("/models/available");
}

export function listOrchestratorWorkflows(): Promise<OrchestratorWorkflow[]> {
  return requestJson<OrchestratorWorkflow[]>("/orchestrator/workflows");
}

export function runOrchestratorWorkflow(payload: {
  workflow_id: string;
  project_id: number | null;
  user_prompt: string;
}): Promise<OrchestratorRunResponse> {
  return requestJson<OrchestratorRunResponse>("/orchestrator/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runAgentTeam(payload: {
  user_prompt: string;
  project_id: number | null;
  agent_keys: string[];
}): Promise<TeamRunResponse> {
  return requestJson<TeamRunResponse>("/agents/team/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
