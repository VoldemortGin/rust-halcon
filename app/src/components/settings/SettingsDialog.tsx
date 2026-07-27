import type { ChangeEvent } from 'react'

import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import { useSettingsStore } from '@/stores/settings-store'

interface SettingsDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
}

export function SettingsDialog({ open, onOpenChange }: SettingsDialogProps) {
  const projectName = useSettingsStore((s) => s.projectName)
  const autoExecute = useSettingsStore((s) => s.autoExecute)
  const debounceMs = useSettingsStore((s) => s.debounceMs)
  const setProjectName = useSettingsStore((s) => s.setProjectName)
  const setAutoExecute = useSettingsStore((s) => s.setAutoExecute)
  const setDebounceMs = useSettingsStore((s) => s.setDebounceMs)

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-sm">
        <DialogHeader>
          <DialogTitle>Settings</DialogTitle>
        </DialogHeader>
        <div className="flex flex-col gap-5">
          <div className="flex flex-col gap-2">
            <Label htmlFor="project-name">Project Name</Label>
            <Input
              id="project-name"
              value={projectName}
              onChange={(e: ChangeEvent<HTMLInputElement>) => setProjectName(e.target.value)}
            />
          </div>

          <div className="flex items-center justify-between">
            <Label htmlFor="auto-execute">Auto-execute pipeline</Label>
            <Switch
              id="auto-execute"
              checked={autoExecute}
              onCheckedChange={setAutoExecute}
            />
          </div>

          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <Label htmlFor="debounce">Debounce delay</Label>
              <span className="text-xs text-muted-foreground">{debounceMs}ms</span>
            </div>
            <Slider
              id="debounce"
              min={100}
              max={1000}
              step={50}
              value={[debounceMs]}
              onValueChange={([v]) => setDebounceMs(v)}
            />
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}
