import { invoke } from '@tauri-apps/api/core'

import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { ScrollArea } from '@/components/ui/scroll-area'
import { OPERATION_GROUPS, formatOp, getDefaultParams } from '@/lib/operations'
import { usePipelineStore } from '@/stores/pipeline-store'

interface AddStepDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
}

export function AddStepDialog({ open, onOpenChange }: AddStepDialogProps) {
  const setSteps = usePipelineStore((s) => s.setSteps)

  const handleAdd = async (op: string) => {
    try {
      await invoke('add_pipeline_step', { op, params: getDefaultParams(op) })
      const pipeline = await invoke<{ steps: { id: string; op: string; params: Record<string, unknown> }[] }>('get_pipeline')
      setSteps(pipeline.steps)
      onOpenChange(false)
    } catch (err) {
      console.error('Failed to add step:', err)
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-sm">
        <DialogHeader>
          <DialogTitle>Add Pipeline Step</DialogTitle>
        </DialogHeader>
        <ScrollArea className="max-h-80">
          <div className="flex flex-col gap-3 pr-3">
            {OPERATION_GROUPS.map((group) => (
              <div key={group.category}>
                <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  {group.category}
                </span>
                <div className="mt-1 flex flex-col">
                  {group.ops.map((op) => (
                    <button
                      key={op.name}
                      type="button"
                      className="rounded-md px-2 py-1.5 text-left text-sm hover:bg-muted"
                      onClick={() => handleAdd(op.name)}
                    >
                      {formatOp(op.name)}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </ScrollArea>
      </DialogContent>
    </Dialog>
  )
}
