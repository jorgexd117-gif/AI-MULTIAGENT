import { Dispatch, FormEvent, SetStateAction, useEffect, useMemo, useRef, useState } from "react";

import {
  assistantChat,
  availableModels,
  createProfile,
  getApiBaseUrl,
  getResolvedApiBaseUrl,
  health,
  listOrchestratorWorkflows,
  listMemories,
  listProfiles,
  listProjects,
  runAgentTeam,
  runOrchestratorWorkflow,
  updateProfile,
  upsertProject,
} from "./api";
import type {
  AgentRunResponse,
  HealthResponse,
  MemoryRecord,
  OrchestratorRunResponse,
  OrchestratorWorkflow,
  Profile,
  Project,
  TeamRunResponse,
} from "./types";

type ProfileEdits = {
  model_name: string;
  system_prompt: string;
};

type AssistantMessage = {
  id: number;
  role: "user" | "assistant";
  text: string;
  source?: string;
};

function normalizeProfileEdits(items: Profile[]): Record<string, ProfileEdits> {
  const output: Record<string, ProfileEdits> = {};
  for (const profile of items) {
    output[profile.agent_key] = {
      model_name: profile.model_name,
      system_prompt: profile.system_prompt,
    };
  }
  return output;
}

function appendMessage(
  setter: Dispatch<SetStateAction<AssistantMessage[]>>,
  role: "user" | "assistant",
  text: string,
  source?: string
): void {
  setter((previous) => [
    ...previous,
    {
      id: Date.now() + Math.floor(Math.random() * 100000),
      role,
      text,
      source,
    },
  ]);
}

export default function App() {
  const [healthState, setHealthState] = useState<HealthResponse | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<number | null>(null);
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [profileEdits, setProfileEdits] = useState<Record<string, ProfileEdits>>({});
  const [models, setModels] = useState<string[]>([]);
  const [workflows, setWorkflows] = useState<OrchestratorWorkflow[]>([]);
  const [memories, setMemories] = useState<MemoryRecord[]>([]);
  const [runResult, setRunResult] = useState<AgentRunResponse | null>(null);
  const [machineTranslation, setMachineTranslation] = useState<Record<string, unknown> | null>(null);
  const [workflowResult, setWorkflowResult] = useState<OrchestratorRunResponse | null>(null);
  const [teamRunResult, setTeamRunResult] = useState<TeamRunResponse | null>(null);

  // Think/Plan/Act agent UI state
  const [thinkInput, setThinkInput] = useState("");
  const [planInput, setPlanInput] = useState("");
  const [actInput, setActInput] = useState("");
  const [thinkOutput, setThinkOutput] = useState<string | null>(null);
  const [planOutput, setPlanOutput] = useState<string | null>(null);
  const [actOutput, setActOutput] = useState<string | null>(null);

  const [newProjectName, setNewProjectName] = useState("");
  const [newProjectPath, setNewProjectPath] = useState("");
  const [newProjectDescription, setNewProjectDescription] = useState("");
  const [workflowInput, setWorkflowInput] = useState("");
  const [selectedWorkflowId, setSelectedWorkflowId] = useState("assistant_quick");
  const [assistantInput, setAssistantInput] = useState("");
  const [teamTaskInput, setTeamTaskInput] = useState("");
  const [selectedTeamAgentKeys, setSelectedTeamAgentKeys] = useState<string[]>([]);
  const [newAgentKey, setNewAgentKey] = useState("");
  const [newAgentName, setNewAgentName] = useState("");
  const [newAgentRole, setNewAgentRole] = useState("");
  const [newAgentModel, setNewAgentModel] = useState("");
  const [newAgentPrompt, setNewAgentPrompt] = useState("");
  const [isTeamRunning, setIsTeamRunning] = useState(false);
  const [assistantMessages, setAssistantMessages] = useState<AssistantMessage[]>([
    {
      id: 1,
      role: "assistant",
      source: "system",
      text: "Asistente listo. Puedes pedirme cambios, preguntas tecnicas o usar 'comando: <instruccion>'.",
    },
  ]);

  const [statusText, setStatusText] = useState("Loading workspace...");
  const [isBusy, setIsBusy] = useState(false);
  const [connectionState, setConnectionState] = useState<"checking" | "online" | "degraded" | "offline">(
    "checking"
  );
  const [resolvedApiBaseUrl, setResolvedApiBaseUrl] = useState(getApiBaseUrl());
  const [lastHealthCheckAt, setLastHealthCheckAt] = useState("");
  const [isTaskRunning, setIsTaskRunning] = useState(false);
  const [isWorkflowRunning, setIsWorkflowRunning] = useState(false);
  const [taskProgress, setTaskProgress] = useState(0);
  const [taskStage, setTaskStage] = useState("Esperando solicitud.");
  const [taskStatus, setTaskStatus] = useState<"idle" | "running" | "done" | "error">("idle");
  const reconnectSyncInFlight = useRef(false);

  const activeProject = useMemo(
    () => projects.find((item) => item.id === selectedProjectId) ?? null,
    [projects, selectedProjectId]
  );

  useEffect(() => {
    void bootstrap();
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void refreshHealth(true);
    }, 8000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    void refreshMemories(selectedProjectId);
  }, [selectedProjectId]);

  useEffect(() => {
    const enabledKeys = profiles.filter((profile) => profile.is_enabled).map((profile) => profile.agent_key);
    setSelectedTeamAgentKeys((previous) => {
      const kept = previous.filter((item) => enabledKeys.includes(item));
      if (kept.length > 0) {
        return kept;
      }
      return enabledKeys.slice(0, 3);
    });
  }, [profiles]);

  useEffect(() => {
    if (!isTaskRunning) {
      return undefined;
    }
    const timer = window.setInterval(() => {
      setTaskProgress((previous) => {
        if (previous >= 92) {
          return previous;
        }
        if (previous < 35) {
          return Math.min(92, previous + 7);
        }
        if (previous < 70) {
          return Math.min(92, previous + 5);
        }
        return Math.min(92, previous + 2);
      });
    }, 450);
    return () => window.clearInterval(timer);
  }, [isTaskRunning]);

  async function reloadWorkspaceData(): Promise<boolean> {
    let hasPartialFailure = false;
    const [projectsRes, profilesRes, modelsRes, workflowsRes] = await Promise.allSettled([
      listProjects(),
      listProfiles(),
      availableModels(),
      listOrchestratorWorkflows(),
    ]);

    if (projectsRes.status === "fulfilled") {
      setProjects(projectsRes.value);
      if (projectsRes.value.length > 0) {
        setSelectedProjectId((previous) => previous ?? projectsRes.value[0].id);
      }
    } else {
      hasPartialFailure = true;
    }

    if (profilesRes.status === "fulfilled") {
      setProfiles(profilesRes.value);
      setProfileEdits(normalizeProfileEdits(profilesRes.value));
    } else {
      hasPartialFailure = true;
    }

    if (modelsRes.status === "fulfilled") {
      setModels(modelsRes.value.models);
    } else {
      hasPartialFailure = true;
    }

    if (workflowsRes.status === "fulfilled") {
      setWorkflows(workflowsRes.value);
      if (workflowsRes.value.length > 0) {
        const exists = workflowsRes.value.some((item) => item.workflow_id === selectedWorkflowId);
        if (!exists) {
          setSelectedWorkflowId(workflowsRes.value[0].workflow_id);
        }
      }
    } else {
      hasPartialFailure = true;
    }

    return !hasPartialFailure;
  }

  async function syncWorkspaceAfterReconnect(): Promise<void> {
    if (reconnectSyncInFlight.current) {
      return;
    }
    reconnectSyncInFlight.current = true;
    try {
      const fullReload = await reloadWorkspaceData();
      if (fullReload) {
        setStatusText("Conexión recuperada. Datos sincronizados automáticamente.");
      } else {
        setConnectionState("degraded");
        setStatusText("Conexión recuperada con carga parcial. Reintentando en segundo plano.");
      }
    } catch (error) {
      setConnectionState("degraded");
      setStatusText(`Conexión recuperada, pero falló la sincronización: ${String(error)}`);
    } finally {
      reconnectSyncInFlight.current = false;
    }
  }

  async function refreshHealth(silent = false, syncOnReconnect = true): Promise<boolean> {
    try {
      const healthRes = await health();
      setHealthState(healthRes);
      let recoveredNow = false;
      setConnectionState((previous) => {
        recoveredNow = previous !== "online";
        return "online";
      });
      setResolvedApiBaseUrl(getResolvedApiBaseUrl());
      setLastHealthCheckAt(new Date().toLocaleTimeString());
      if (syncOnReconnect && recoveredNow) {
        void syncWorkspaceAfterReconnect();
      }
      return true;
    } catch (error) {
      setConnectionState((previous) =>
        previous === "online" || previous === "degraded" ? "degraded" : "offline"
      );
      setResolvedApiBaseUrl(getApiBaseUrl());
      if (!silent) {
        setStatusText(`Connection error: ${String(error)}`);
      }
      return false;
    }
  }

  async function bootstrap(): Promise<void> {
    try {
      setIsBusy(true);
      const isHealthy = await refreshHealth(true, false);
      const fullReload = isHealthy ? await reloadWorkspaceData() : false;

      if (isHealthy && fullReload) {
        setStatusText("Ready. API and UI are connected.");
      } else if (isHealthy) {
        setConnectionState("degraded");
        setStatusText("API online with partial data. Retry pending resources.");
      } else {
        setStatusText("Connection error: backend health probe failed.");
      }
    } catch (error) {
      setStatusText(`Connection error: ${String(error)}`);
    } finally {
      setIsBusy(false);
    }
  }

  async function refreshMemories(projectId: number | null): Promise<void> {
    try {
      const response = await listMemories({ project_id: projectId, limit: 20 });
      setMemories(response);
      setConnectionState((previous) => (previous === "offline" ? "degraded" : previous));
    } catch {
      setMemories([]);
      void refreshHealth(true);
    }
  }

  async function refreshModels(): Promise<void> {
    try {
      const response = await availableModels();
      setModels(response.models);
      setStatusText("Model catalog refreshed.");
      setConnectionState((previous) => (previous === "offline" ? "degraded" : previous));
    } catch (error) {
      setStatusText(`Could not refresh models: ${String(error)}`);
      void refreshHealth(true);
    }
  }

  async function handleRunWorkflow(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (!selectedWorkflowId) {
      setStatusText("Selecciona un workflow para ejecutar.");
      return;
    }

    try {
      setIsWorkflowRunning(true);
      const response = await runOrchestratorWorkflow({
        workflow_id: selectedWorkflowId,
        project_id: selectedProjectId,
        user_prompt: workflowInput.trim(),
      });
      setWorkflowResult(response);
      if (response.output?.assistant && typeof response.output.assistant === "object") {
        const assistantOutput = response.output.assistant as { reply?: unknown; source?: unknown };
        if (typeof assistantOutput.reply === "string") {
          appendMessage(
            setAssistantMessages,
            "assistant",
            assistantOutput.reply,
            typeof assistantOutput.source === "string" ? assistantOutput.source : "orchestrator"
          );
        }
      }
      setStatusText(`Workflow ${response.workflow_id}: ${response.status}.`);
    } catch (error) {
      setStatusText(`Workflow error: ${String(error)}`);
    } finally {
      setIsWorkflowRunning(false);
    }
  }

  async function handleCreateProject(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (!newProjectName.trim() || !newProjectPath.trim()) {
      setStatusText("Project name and path are required.");
      return;
    }

    try {
      setIsBusy(true);
      const project = await upsertProject({
        name: newProjectName.trim(),
        root_path: newProjectPath.trim(),
        description: newProjectDescription.trim(),
      });
      const updatedProjects = await listProjects();
      setProjects(updatedProjects);
      setSelectedProjectId(project.id);
      setNewProjectName("");
      setNewProjectPath("");
      setNewProjectDescription("");
      setStatusText(`Project saved: ${project.name}`);
    } catch (error) {
      setStatusText(`Project save failed: ${String(error)}`);
    } finally {
      setIsBusy(false);
    }
  }

  function isAgentAvailable(kind: "think" | "plan" | "act"): boolean {
    const patterns: Record<string, RegExp[]> = {
      think: [/think/i, /thought/i, /razon|pensar|pensamiento/i],
      plan: [/plan/i, /planner/i, /planific/i],
      act: [/act/i, /action/i, /accion/i],
    };
    const regs = patterns[kind];
    return profiles.some((p) => regs.some((r) => r.test(p.display_name) || r.test(p.role) || r.test(p.agent_key)));
  }

  async function runTypedAgent(kind: "think" | "plan" | "act", text: string): Promise<string> {
    // Route via assistantChat with a lightweight directive to bias the orchestrator
    const prefix = kind === "think" ? "[THINK] " : kind === "plan" ? "[PLAN] " : "[ACT] ";
    const message = `${prefix}${text}`.trim();
    const res = await assistantChat({ message, project_id: selectedProjectId });
    return res.reply;
  }

  async function handleThinkSubmit(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    const text = thinkInput.trim();
    if (!text) {
      setStatusText("Escribe un prompt para el agente de Pensar.");
      return;
    }
    try {
      setIsBusy(true);
      const out = await runTypedAgent("think", text);
      setThinkOutput(out);
      setStatusText("Pensar: completado.");
    } catch (err) {
      setStatusText(`Pensar: error: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  }

  async function handlePlanSubmit(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    const text = planInput.trim();
    if (!text) {
      setStatusText("Escribe un prompt para el agente de Planificación.");
      return;
    }
    try {
      setIsBusy(true);
      const out = await runTypedAgent("plan", text);
      setPlanOutput(out);
      setStatusText("Planificación: completado.");
    } catch (err) {
      setStatusText(`Planificación: error: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  }

  async function handleActSubmit(e: FormEvent<HTMLFormElement>): Promise<void> {
    e.preventDefault();
    const text = actInput.trim();
    if (!text) {
      setStatusText("Escribe un prompt para el agente de Acción.");
      return;
    }
    try {
      setIsBusy(true);
      const out = await runTypedAgent("act", text);
      setActOutput(out);
      setStatusText("Acción: completado.");
    } catch (err) {
      setStatusText(`Acción: error: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  }

  async function handleSaveProfile(agentKey: string): Promise<void> {
    const edit = profileEdits[agentKey];
    if (!edit) {
      return;
    }

    try {
      setIsBusy(true);
      await updateProfile(agentKey, {
        model_name: edit.model_name,
        system_prompt: edit.system_prompt,
      });
      const freshProfiles = await listProfiles();
      setProfiles(freshProfiles);
      setProfileEdits(normalizeProfileEdits(freshProfiles));
      setStatusText(`Profile updated: ${agentKey}`);
    } catch (error) {
      setStatusText(`Profile update failed: ${String(error)}`);
    } finally {
      setIsBusy(false);
    }
  }

  function toggleTeamAgent(agentKey: string): void {
    setSelectedTeamAgentKeys((previous) => {
      if (previous.includes(agentKey)) {
        return previous.filter((item) => item !== agentKey);
      }
      return [...previous, agentKey];
    });
  }

  async function handleCreateAgent(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const key = newAgentKey.trim().toLowerCase();
    const name = newAgentName.trim();
    const role = newAgentRole.trim();
    const model = newAgentModel.trim();
    const prompt = newAgentPrompt.trim();

    if (!key || !name || !role || !model || !prompt) {
      setStatusText("Completa key, nombre, rol, modelo y prompt del nuevo agente.");
      return;
    }

    try {
      setIsBusy(true);
      await createProfile({
        agent_key: key,
        display_name: name,
        role,
        model_name: model,
        system_prompt: prompt,
        is_enabled: true,
      });
      const freshProfiles = await listProfiles();
      setProfiles(freshProfiles);
      setProfileEdits(normalizeProfileEdits(freshProfiles));
      setNewAgentKey("");
      setNewAgentName("");
      setNewAgentRole("");
      setNewAgentPrompt("");
      setStatusText(`Agente creado: ${key}`);
    } catch (error) {
      setStatusText(`No se pudo crear el agente: ${String(error)}`);
    } finally {
      setIsBusy(false);
    }
  }

  async function handleRunAgentTeam(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const prompt = teamTaskInput.trim();
    if (!prompt) {
      setStatusText("Escribe la tarea que quieres resolver con el equipo de agentes.");
      return;
    }
    if (selectedTeamAgentKeys.length === 0) {
      setStatusText("Selecciona al menos un agente para ejecutar la tarea.");
      return;
    }

    try {
      setIsTeamRunning(true);
      const response = await runAgentTeam({
        user_prompt: prompt,
        project_id: selectedProjectId,
        agent_keys: selectedTeamAgentKeys,
      });
      setTeamRunResult(response);
      appendMessage(setAssistantMessages, "assistant", response.final_output, "team");
      setStatusText(`Equipo ejecutado: ${response.steps.length} agentes.`);
    } catch (error) {
      setStatusText(`Fallo en equipo de agentes: ${String(error)}`);
    } finally {
      setIsTeamRunning(false);
    }
  }

  async function handleAssistantSend(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const text = assistantInput.trim();
    if (!text) {
      setStatusText("Write a request for the assistant.");
      return;
    }

    appendMessage(setAssistantMessages, "user", text);
    setAssistantInput("");
    setIsTaskRunning(true);
    setTaskStatus("running");
    setTaskProgress(10);
    setTaskStage("Traduciendo solicitud a formato maquina...");

    try {
      setIsBusy(true);
      const response = await assistantChat({
        message: text,
        project_id: selectedProjectId,
      });
      setTaskProgress((previous) => Math.max(previous, 80));
      setTaskStage("Procesando respuesta del agente...");

      appendMessage(setAssistantMessages, "assistant", response.reply, response.source);
      setMachineTranslation(response.machine_translation ?? null);

      if (Object.keys(response.sections).length > 0) {
        setRunResult({
          sections: response.sections,
          final_output: response.reply,
        });
      }

      const nextProjectId = response.project_id;
      if (nextProjectId !== selectedProjectId) {
        setSelectedProjectId(nextProjectId);
      }

      if (response.source === "control") {
        const [updatedProjects, updatedProfiles] = await Promise.all([
          listProjects(),
          listProfiles(),
        ]);
        setProjects(updatedProjects);
        setProfiles(updatedProfiles);
        setProfileEdits(normalizeProfileEdits(updatedProfiles));
      }

      await refreshMemories(nextProjectId);
      const intent =
        typeof response.machine_translation?.intent === "string"
          ? response.machine_translation.intent
          : "n/a";
      const routeRaw = response.machine_translation?.route;
      const routeTarget =
        routeRaw &&
        typeof routeRaw === "object" &&
        "target" in routeRaw &&
        typeof (routeRaw as { target?: unknown }).target === "string"
          ? (routeRaw as { target: string }).target
          : "n/a";
      setTaskProgress(100);
      setTaskStatus("done");
      setTaskStage(`Completado: ${intent} -> ${routeTarget}.`);
      setStatusText(`Assistant responded via ${response.source}. Intent: ${intent}.`);
    } catch (error) {
      const errorText = `Assistant error: ${String(error)}`;
      appendMessage(setAssistantMessages, "assistant", errorText, "error");
      setStatusText(errorText);
      void refreshHealth(true);
      setTaskProgress(100);
      setTaskStatus("error");
      setTaskStage("Error al resolver la tarea.");
    } finally {
      setIsBusy(false);
      setIsTaskRunning(false);
      window.setTimeout(() => {
        setTaskProgress(0);
        setTaskStatus("idle");
        setTaskStage("Esperando solicitud.");
      }, 1400);
    }
  }

  return (
    <div className="page">
      <header className="hero">
        <div>
          <p className="eyebrow">LANGGRAPH CONTROL SURFACE</p>
          <h1>Visual Operations Console</h1>
          <p className="subtitle">
            API: {resolvedApiBaseUrl}
            {resolvedApiBaseUrl !== getApiBaseUrl() ? ` (config: ${getApiBaseUrl()})` : ""}
          </p>
        </div>
        <div className="status-pills">
          <span className={`pill ${connectionState}`}>
            Health: {connectionState === "online" ? healthState?.status ?? "ok" : connectionState}
          </span>
          <span className="pill">DB: {healthState?.db_path ?? "n/a"}</span>
          <span className="pill">Last check: {lastHealthCheckAt || "pending"}</span>
        </div>
      </header>

      <main className="layout">
        <section className="panel">
          <h2>Projects</h2>
          <div className="list">
            {projects.map((project) => (
              <button
                key={project.id}
                className={`list-item ${project.id === selectedProjectId ? "active" : ""}`}
                onClick={() => setSelectedProjectId(project.id)}
                type="button"
              >
                <strong>{project.name}</strong>
                <span>{project.root_path}</span>
              </button>
            ))}
            {projects.length === 0 && <p className="muted">No projects yet.</p>}
          </div>

          <form className="stack" onSubmit={handleCreateProject}>
            <h3>Create or Update Project</h3>
            <input
              value={newProjectName}
              onChange={(event) => setNewProjectName(event.target.value)}
              placeholder="Project name"
            />
            <input
              value={newProjectPath}
              onChange={(event) => setNewProjectPath(event.target.value)}
              placeholder="Absolute path"
            />
            <textarea
              value={newProjectDescription}
              onChange={(event) => setNewProjectDescription(event.target.value)}
              placeholder="Description"
              rows={3}
            />
            <button disabled={isBusy} type="submit">
              Save Project
            </button>
          </form>
        </section>

        <section className="panel accent">
          <h2>Assistant Copilot</h2>
          <p className="muted">
            Active project: <strong>{activeProject?.name ?? "none"}</strong>
          </p>

          <article className={`task-progress-card ${taskStatus}`}>
            <header>
              <strong>Avance de tarea</strong>
              <span>{taskProgress}%</span>
            </header>
            <div className="task-progress-track">
              <div className="task-progress-fill" style={{ width: `${taskProgress}%` }} />
            </div>
            <p>{taskStage}</p>
          </article>

          <div className="assistant-log">
            {assistantMessages.map((message) => (
              <article key={message.id} className={`assistant-msg ${message.role}`}>
                <header>
                  <strong>{message.role === "user" ? "You" : "Assistant"}</strong>
                  {message.source && <span>{message.source}</span>}
                </header>
                <pre>{message.text}</pre>
              </article>
            ))}
          </div>

          <form className="stack" onSubmit={handleAssistantSend}>
            <textarea
              value={assistantInput}
              onChange={(event) => setAssistantInput(event.target.value)}
              rows={4}
              placeholder="Ask in natural language. You can also use: comando: <instruction>"
            />
            <button disabled={isBusy} type="submit">
              Send to Assistant
            </button>
          </form>

          <article className="machine-card">
            <h3>Prompt to Machine IR</h3>
            <pre>
              {machineTranslation
                ? JSON.stringify(machineTranslation, null, 2)
                : "No machine translation yet."}
            </pre>
          </article>

          <div className="result-grid">
            <article>
              <h3>Thought</h3>
              <pre>{runResult?.sections.thought ?? "No output yet."}</pre>
            </article>
            <article>
              <h3>Review</h3>
              <pre>{runResult?.sections.review ?? "No output yet."}</pre>
            </article>
            <article>
              <h3>Action</h3>
              <pre>{runResult?.sections.action ?? runResult?.final_output ?? "No output yet."}</pre>
            </article>
          </div>
        </section>

        {/* Think/Plan/Act Agents */}
        <section className="panel">
          <h2>Agentes: Pensar, Planificar, Actuar</h2>
          <div className="result-grid">
            {isAgentAvailable("think") && (
              <article>
                <h3>Pensar</h3>
                <form className="stack" onSubmit={handleThinkSubmit}>
                  <textarea
                    value={thinkInput}
                    onChange={(e) => setThinkInput(e.target.value)}
                    rows={3}
                    placeholder="Prompt para el agente de Pensar"
                  />
                  <button disabled={isBusy} type="submit">Ejecutar Pensar</button>
                </form>
                <pre>{thinkOutput ?? "Sin salida aún."}</pre>
              </article>
            )}

            {isAgentAvailable("plan") && (
              <article>
                <h3>Planificar</h3>
                <form className="stack" onSubmit={handlePlanSubmit}>
                  <textarea
                    value={planInput}
                    onChange={(e) => setPlanInput(e.target.value)}
                    rows={3}
                    placeholder="Prompt para el agente de Planificación"
                  />
                  <button disabled={isBusy} type="submit">Ejecutar Planificar</button>
                </form>
                <pre>{planOutput ?? "Sin salida aún."}</pre>
              </article>
            )}

            {isAgentAvailable("act") && (
              <article>
                <h3>Acción</h3>
                <form className="stack" onSubmit={handleActSubmit}>
                  <textarea
                    value={actInput}
                    onChange={(e) => setActInput(e.target.value)}
                    rows={3}
                    placeholder="Prompt para el agente de Acción"
                  />
                  <button disabled={isBusy} type="submit">Ejecutar Acción</button>
                </form>
                <pre>{actOutput ?? "Sin salida aún."}</pre>
              </article>
            )}

            {!isAgentAvailable("think") && !isAgentAvailable("plan") && !isAgentAvailable("act") && (
              <article>
                <p className="muted">No se detectaron agentes funcionales para Pensar/Planificar/Actuar en los perfiles.</p>
              </article>
            )}
          </div>
        </section>

        {/* Results Visualizer */}
        <section className="panel">
          <h2>Visualizador de Resultados</h2>
          <div className="result-grid">
            <article>
              <h3>Resumen</h3>
              <pre>{runResult?.final_output ?? planOutput ?? thinkOutput ?? actOutput ?? "Sin resultados."}</pre>
            </article>
            <article>
              <h3>Secciones (si disponibles)</h3>
              <pre>{runResult ? JSON.stringify(runResult.sections, null, 2) : "n/a"}</pre>
            </article>
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h2>Profiles and Memory</h2>
            <button disabled={isBusy} onClick={() => void refreshModels()} type="button">
              Refresh Models
            </button>
          </div>

          <article className="orchestrator-card">
            <h3>LangChain Orchestrator</h3>
            <p className="muted">Ejecuta flujos operativos (diagnostico, asistente rapido, pipeline completo).</p>
            <form className="stack" onSubmit={handleRunWorkflow}>
              <label>
                Workflow
                <select
                  value={selectedWorkflowId}
                  onChange={(event) => setSelectedWorkflowId(event.target.value)}
                >
                  {workflows.map((workflow) => (
                    <option key={workflow.workflow_id} value={workflow.workflow_id}>
                      {workflow.name}
                    </option>
                  ))}
                  {workflows.length === 0 && <option value="">Sin workflows</option>}
                </select>
              </label>
              <textarea
                value={workflowInput}
                onChange={(event) => setWorkflowInput(event.target.value)}
                rows={3}
                placeholder="Prompt opcional para assistant_quick / agent_full"
              />
              <button disabled={isWorkflowRunning || isBusy || workflows.length === 0} type="submit">
                {isWorkflowRunning ? "Running..." : "Run Workflow"}
              </button>
            </form>
            <pre>
              {workflowResult
                ? JSON.stringify(
                    {
                      workflow: workflowResult.workflow_id,
                      status: workflowResult.status,
                      summary: workflowResult.summary,
                      steps: workflowResult.steps,
                    },
                    null,
                    2
                  )
                : "Sin ejecuciones de orquestador."}
            </pre>
          </article>

          <article className="team-builder-card">
            <h3>Crear Agente</h3>
            <p className="muted">Define nuevos agentes con rol, modelo y prompt para colaborar en tareas.</p>
            <form className="stack" onSubmit={handleCreateAgent}>
              <input
                value={newAgentKey}
                onChange={(event) => setNewAgentKey(event.target.value)}
                placeholder="agent_key (ej: researcher)"
              />
              <input
                value={newAgentName}
                onChange={(event) => setNewAgentName(event.target.value)}
                placeholder="Nombre visible (ej: Research Agent)"
              />
              <input
                value={newAgentRole}
                onChange={(event) => setNewAgentRole(event.target.value)}
                placeholder="Rol (ej: investigador)"
              />
              <select value={newAgentModel} onChange={(event) => setNewAgentModel(event.target.value)}>
                <option value="">Selecciona modelo</option>
                {models.map((model) => (
                  <option key={model} value={model}>
                    {model}
                  </option>
                ))}
              </select>
              <textarea
                value={newAgentPrompt}
                onChange={(event) => setNewAgentPrompt(event.target.value)}
                rows={4}
                placeholder="Prompt del nuevo agente"
              />
              <button disabled={isBusy} type="submit">
                Crear Agente
              </button>
            </form>
          </article>

          <article className="team-builder-card">
            <h3>Equipo de Agentes</h3>
            <p className="muted">
              Selecciona agentes para ejecutar la tarea en cadena. Cada salida alimenta al siguiente rol.
            </p>
            <form className="stack" onSubmit={handleRunAgentTeam}>
              <div className="agent-check-list">
                {profiles.map((profile) => (
                  <label key={profile.agent_key} className={`agent-check ${!profile.is_enabled ? "disabled" : ""}`}>
                    <input
                      checked={selectedTeamAgentKeys.includes(profile.agent_key)}
                      disabled={!profile.is_enabled}
                      onChange={() => toggleTeamAgent(profile.agent_key)}
                      type="checkbox"
                    />
                    <span>
                      {profile.display_name} ({profile.role})
                    </span>
                  </label>
                ))}
              </div>
              <textarea
                value={teamTaskInput}
                onChange={(event) => setTeamTaskInput(event.target.value)}
                rows={4}
                placeholder="Tarea para resolver con el equipo"
              />
              <button disabled={isBusy || isTeamRunning || selectedTeamAgentKeys.length === 0} type="submit">
                {isTeamRunning ? "Ejecutando..." : "Ejecutar Equipo"}
              </button>
            </form>
            <pre>
              {teamRunResult
                ? JSON.stringify(
                    {
                      prompt: teamRunResult.user_prompt,
                      final_output: teamRunResult.final_output,
                      steps: teamRunResult.steps,
                    },
                    null,
                    2
                  )
                : "Sin ejecuciones del equipo de agentes."}
            </pre>
          </article>

          <div className="stack">
            {profiles.map((profile) => {
              const edit = profileEdits[profile.agent_key];
              const options = Array.from(new Set([...(models || []), edit?.model_name || ""]))
                .filter(Boolean)
                .sort((a, b) => a.localeCompare(b));

              return (
                <article className="profile-card" key={profile.agent_key}>
                  <h3>{profile.display_name}</h3>
                  <label>
                    Model
                    <select
                      value={edit?.model_name ?? ""}
                      onChange={(event) =>
                        setProfileEdits((previous) => ({
                          ...previous,
                          [profile.agent_key]: {
                            model_name: event.target.value,
                            system_prompt: previous[profile.agent_key]?.system_prompt ?? "",
                          },
                        }))
                      }
                    >
                      {options.map((option) => (
                        <option key={option} value={option}>
                          {option}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Prompt
                    <textarea
                      value={edit?.system_prompt ?? ""}
                      onChange={(event) =>
                        setProfileEdits((previous) => ({
                          ...previous,
                          [profile.agent_key]: {
                            model_name: previous[profile.agent_key]?.model_name ?? "",
                            system_prompt: event.target.value,
                          },
                        }))
                      }
                      rows={5}
                    />
                  </label>
                  <button disabled={isBusy} onClick={() => void handleSaveProfile(profile.agent_key)} type="button">
                    Save Profile
                  </button>
                </article>
              );
            })}
          </div>

          <h3>Recent Memory</h3>
          <div className="memory-list">
            {memories.map((item) => (
              <article key={item.id} className="memory-item">
                <header>
                  <strong>{item.memory_type}</strong>
                  <span>{new Date(item.created_at).toLocaleString()}</span>
                </header>
                <pre>{item.content}</pre>
              </article>
            ))}
            {memories.length === 0 && <p className="muted">No memory rows found.</p>}
          </div>
        </section>
      </main>

      <footer className="status-bar">{statusText}</footer>
    </div>
  );
}
