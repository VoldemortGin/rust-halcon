import { create } from 'zustand'

interface PipelineStep {
  id: string
  op: string
  params: Record<string, unknown>
  durationMs?: number
}

interface PipelineState {
  steps: PipelineStep[]
  selectedStepId: string | null
  isExecuting: boolean
  totalDurationMs: number
  resultImage: string | null

  setSteps: (steps: PipelineStep[]) => void
  selectStep: (id: string | null) => void
  setExecuting: (executing: boolean) => void
  setTotalDuration: (ms: number) => void
  setResultImage: (url: string | null) => void
  updateStepParams: (stepId: string, params: Record<string, unknown>) => void
}

export const usePipelineStore = create<PipelineState>((set) => ({
  steps: [],
  selectedStepId: null,
  isExecuting: false,
  totalDurationMs: 0,
  resultImage: null,

  setSteps: (steps) => set({ steps }),
  selectStep: (selectedStepId) => set({ selectedStepId }),
  setExecuting: (isExecuting) => set({ isExecuting }),
  setTotalDuration: (totalDurationMs) => set({ totalDurationMs }),
  setResultImage: (resultImage) => set({ resultImage }),
  updateStepParams: (stepId, params) =>
    set((state) => ({
      steps: state.steps.map((s) =>
        s.id === stepId ? { ...s, params: { ...s.params, ...params } } : s,
      ),
    })),
}))
