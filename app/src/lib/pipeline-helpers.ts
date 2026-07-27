import { invoke } from '@tauri-apps/api/core'

interface StepInfo {
  id: string
  op: string
  params: Record<string, unknown>
}

interface PipelineInfo {
  steps: StepInfo[]
}

interface ExecuteResult {
  results: Array<{
    step_id: string
    duration_ms: number
    output_type: string
    output_preview: string | null
  }>
  total_duration_ms: number
  final_image: string | null
}

export async function fetchPipeline(): Promise<PipelineInfo> {
  return invoke<PipelineInfo>('get_pipeline')
}

export async function addStep(op: string, params: Record<string, unknown>): Promise<StepInfo> {
  return invoke<StepInfo>('add_pipeline_step', { op, params })
}

export async function removeStep(stepId: string): Promise<void> {
  return invoke<void>('remove_pipeline_step', { stepId })
}

export async function executePipeline(): Promise<ExecuteResult> {
  return invoke<ExecuteResult>('execute_pipeline')
}

export async function getAvailableOperations(): Promise<string[]> {
  return invoke<string[]>('get_available_operations')
}
