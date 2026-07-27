import { useState } from 'react'

import { invoke } from '@tauri-apps/api/core'
import { Loader2, Play, Plus, Trash2 } from 'lucide-react'

import { AddStepDialog } from '@/components/sidebar/AddStepDialog'
import { Button } from '@/components/ui/button'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Separator } from '@/components/ui/separator'
import { usePipelineStore } from '@/stores/pipeline-store'

function formatOp(op: string): string {
  return op.replace(/([A-Z])/g, ' $1').trim()
}

export function PipelineSidebar() {
  const [dialogOpen, setDialogOpen] = useState(false)

  const steps = usePipelineStore((s) => s.steps)
  const selectedStepId = usePipelineStore((s) => s.selectedStepId)
  const isExecuting = usePipelineStore((s) => s.isExecuting)
  const totalDurationMs = usePipelineStore((s) => s.totalDurationMs)
  const setSteps = usePipelineStore((s) => s.setSteps)
  const selectStep = usePipelineStore((s) => s.selectStep)
  const setExecuting = usePipelineStore((s) => s.setExecuting)
  const setTotalDuration = usePipelineStore((s) => s.setTotalDuration)
  const setResultImage = usePipelineStore((s) => s.setResultImage)

  const handleRun = async () => {
    if (steps.length === 0) return
    setExecuting(true)
    try {
      const result = await invoke<{
        results: { step_id: string; duration_ms: number; output_type: string; output_preview: string }[]
        total_duration_ms: number
        final_image: string
      }>('execute_pipeline')

      const durationMap = new Map(result.results.map((r) => [r.step_id, r.duration_ms]))
      setSteps(steps.map((step) => ({ ...step, durationMs: durationMap.get(step.id) })))
      setTotalDuration(result.total_duration_ms)
      setResultImage(result.final_image)
    } catch (err) {
      console.error('Pipeline execution failed:', err)
    } finally {
      setExecuting(false)
    }
  }

  const handleRemove = async (stepId: string) => {
    try {
      await invoke('remove_pipeline_step', { stepId })
      const pipeline = await invoke<{ steps: { id: string; op: string; params: Record<string, unknown> }[] }>('get_pipeline')
      setSteps(pipeline.steps)
      if (selectedStepId === stepId) {
        selectStep(null)
      }
    } catch (err) {
      console.error('Failed to remove step:', err)
    }
  }

  return (
    <div className="flex w-60 flex-col">
      <div className="flex items-center justify-between px-3 py-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Pipeline
        </span>
        <div className="flex items-center gap-1">
          <Button variant="ghost" size="icon-xs" onClick={() => setDialogOpen(true)}>
            <Plus />
          </Button>
          <Button variant="ghost" size="icon-xs" onClick={handleRun} disabled={isExecuting || steps.length === 0}>
            {isExecuting ? <Loader2 className="animate-spin" /> : <Play />}
          </Button>
        </div>
      </div>

      <Separator />

      {steps.length === 0 ? (
        <div className="flex flex-1 items-center justify-center px-3">
          <p className="text-center text-xs text-muted-foreground">
            No pipeline steps. Click + to add.
          </p>
        </div>
      ) : (
        <ScrollArea className="flex-1">
          <div className="flex flex-col gap-px p-1">
            {steps.map((step, index) => (
              <button
                key={step.id}
                type="button"
                className={`group flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm transition-colors hover:bg-muted ${
                  selectedStepId === step.id ? 'ring-2 ring-primary bg-muted' : ''
                }`}
                onClick={() => selectStep(step.id)}
              >
                <span className="w-5 shrink-0 text-xs text-muted-foreground text-right">
                  {index + 1}
                </span>
                <span className="flex-1 truncate">{formatOp(step.op)}</span>
                {step.durationMs != null && (
                  <span className="shrink-0 rounded bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">
                    {step.durationMs.toFixed(1)}ms
                  </span>
                )}
                <Button
                  variant="ghost"
                  size="icon-xs"
                  className="shrink-0 opacity-0 group-hover:opacity-100"
                  onClick={(e) => {
                    e.stopPropagation()
                    handleRemove(step.id)
                  }}
                >
                  <Trash2 />
                </Button>
              </button>
            ))}
          </div>
        </ScrollArea>
      )}

      {totalDurationMs > 0 && (
        <>
          <Separator />
          <div className="px-3 py-2">
            <span className="text-xs text-muted-foreground">
              Total: {totalDurationMs.toFixed(1)}ms
            </span>
          </div>
        </>
      )}

      <AddStepDialog open={dialogOpen} onOpenChange={setDialogOpen} />
    </div>
  )
}
