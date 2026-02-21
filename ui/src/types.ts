export type HealthResponse = {
  status: string;
  db_path: string;
  db_backend?: string;
  db_notice?: string | null;
};

export type Project = {
  id: number;
  name: string;
  root_path: string;
  description: string;
  created_at: string;
};

export type Profile = {
  id: number;
  agent_key: string;
  display_name: string;
  role: string;
  system_prompt: string;
  model_name: string;
  is_enabled: boolean;
  created_at: string;
  updated_at: string;
};

export type MemoryRecord = {
  id: number;
  project_id: number | null;
  memory_type: string;
  content: string;
  metadata: Record<string, unknown>;
  relevance: number;
  created_at: string;
};

export type AgentRunResponse = {
  sections: Record<string, string>;
  final_output: string;
};

export type AssistantChatResponse = {
  reply: string;
  source: string;
  project_id: number | null;
  sections: Record<string, string>;
  machine_translation: Record<string, unknown>;
};

export type AvailableModelsResponse = {
  models: string[];
};

export type OrchestratorWorkflow = {
  workflow_id: string;
  name: string;
  description: string;
  steps: string[];
};

export type OrchestratorStepResult = {
  step: string;
  status: string;
  detail: string;
  duration_ms: number;
};

export type OrchestratorRunResponse = {
  workflow_id: string;
  status: string;
  summary: string;
  steps: OrchestratorStepResult[];
  output: Record<string, unknown>;
};

export type TeamRunStep = {
  agent_key: string;
  display_name: string;
  role: string;
  model_name: string;
  status: string;
  output: string;
};

export type TeamRunResponse = {
  project_id: number | null;
  user_prompt: string;
  final_output: string;
  steps: TeamRunStep[];
};
