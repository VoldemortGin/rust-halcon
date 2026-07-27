import type { ChangeEvent } from 'react'
import { useCallback, useMemo, useState } from 'react'

import { invoke } from '@tauri-apps/api/core'
import { Search } from 'lucide-react'

import {
  Dialog,
  DialogContent,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import { OPERATION_GROUPS, formatOp, getDefaultParams } from '@/lib/operations'
import { usePipelineStore } from '@/stores/pipeline-store'

interface SearchDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
}

export function SearchDialog({ open, onOpenChange }: SearchDialogProps) {
  const [query, setQuery] = useState('')
  const setSteps = usePipelineStore((s) => s.setSteps)

  const filtered = useMemo(() => {
    const q = query.toLowerCase().trim()
    if (!q) return OPERATION_GROUPS
    return OPERATION_GROUPS
      .map((group) => ({
        category: group.category,
        ops: group.ops.filter(
          (op) =>
            op.name.toLowerCase().includes(q) ||
            op.description.toLowerCase().includes(q) ||
            op.category.toLowerCase().includes(q),
        ),
      }))
      .filter((group) => group.ops.length > 0)
  }, [query])

  const handleAdd = useCallback(
    async (op: string) => {
      try {
        await invoke('add_pipeline_step', { op, params: getDefaultParams(op) })
        const pipeline = await invoke<{
          steps: { id: string; op: string; params: Record<string, unknown> }[]
        }>('get_pipeline')
        setSteps(pipeline.steps)
        onOpenChange(false)
        setQuery('')
      } catch (err) {
        console.error('Failed to add step:', err)
      }
    },
    [setSteps, onOpenChange],
  )

  const handleOpenChange = useCallback(
    (next: boolean) => {
      onOpenChange(next)
      if (!next) setQuery('')
    },
    [onOpenChange],
  )

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent showCloseButton={false} className="sm:max-w-md gap-0 p-0">
        <div className="flex items-center gap-2 border-b px-3">
          <Search className="h-4 w-4 shrink-0 text-muted-foreground" />
          <Input
            placeholder="Search operations..."
            value={query}
            onChange={(e: ChangeEvent<HTMLInputElement>) => setQuery(e.target.value)}
            className="h-10 border-0 shadow-none focus-visible:ring-0"
          />
        </div>
        <ScrollArea className="max-h-72">
          <div className="flex flex-col gap-2 p-3">
            {filtered.length === 0 && (
              <p className="py-4 text-center text-sm text-muted-foreground">
                No operations found
              </p>
            )}
            {filtered.map((group) => (
              <div key={group.category}>
                <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  {group.category}
                </span>
                <div className="mt-1 flex flex-col">
                  {group.ops.map((op) => (
                    <button
                      key={op.name}
                      type="button"
                      className="flex flex-col rounded-md px-2 py-1.5 text-left hover:bg-muted"
                      onClick={() => handleAdd(op.name)}
                    >
                      <span className="text-sm">{formatOp(op.name)}</span>
                      <span className="text-xs text-muted-foreground">{op.description}</span>
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </ScrollArea>
        <div className="border-t px-3 py-2">
          <span className="text-xs text-muted-foreground">
            <kbd className="rounded border bg-muted px-1 py-0.5 text-[10px]">Esc</kbd> to close
          </span>
        </div>
      </DialogContent>
    </Dialog>
  )
}
