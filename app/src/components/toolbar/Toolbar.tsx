import { useEffect, useState } from 'react'

import { invoke } from '@tauri-apps/api/core'
import { open } from '@tauri-apps/plugin-dialog'
import { Download, FolderOpen, Loader2, Play, Save, Settings, Square } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Separator } from '@/components/ui/separator'
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import { useAppStore } from '@/stores/app-store'
import { usePipelineStore } from '@/stores/pipeline-store'

function ToolbarButton({
  icon: Icon,
  tooltip,
  onClick,
  disabled,
}: {
  icon: React.ComponentType<{ className?: string }>
  tooltip: string
  onClick: () => void
  disabled?: boolean
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          className="h-7 w-7"
          onClick={onClick}
          disabled={disabled}
        >
          <Icon className="h-4 w-4" />
        </Button>
      </TooltipTrigger>
      <TooltipContent>{tooltip}</TooltipContent>
    </Tooltip>
  )
}

export function Toolbar() {
  const [loading, setLoading] = useState(false)
  const image = useAppStore((s) => s.image)
  const isExecuting = usePipelineStore((s) => s.isExecuting)
  const steps = usePipelineStore((s) => s.steps)

  const loadImageFromPath = async (path: string) => {
    setLoading(true)
    try {
      const result = await invoke<{
        width: number
        height: number
        format: string
        data_url: string
      }>('open_image', { path })

      useAppStore.getState().setImage({
        width: result.width,
        height: result.height,
        format: result.format,
        dataUrl: result.data_url,
        filePath: path,
      })
    } catch (err) {
      console.error('Failed to open image:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleOpen = async () => {
    try {
      const path = await open({
        filters: [
          {
            name: 'Images',
            extensions: ['png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'],
          },
        ],
      })
      if (!path) return
      await loadImageFromPath(path)
    } catch (err) {
      console.error('Failed to open image:', err)
    }
  }

  useEffect(() => {
    const handler = () => {
      handleOpen()
    }
    window.addEventListener('app:open-image', handler)
    return () => window.removeEventListener('app:open-image', handler)
  }, [])

  const handleRun = async () => {
    if (!image) return
    const store = usePipelineStore.getState()
    store.setExecuting(true)
    try {
      const result = await invoke<{
        step_durations: number[]
        total_duration_ms: number
        result_image: string | null
      }>('execute_pipeline')
      store.setTotalDuration(result.total_duration_ms)
      store.setResultImage(result.result_image)
      store.setSteps(
        store.steps.map((step, i) => ({
          ...step,
          durationMs: result.step_durations[i],
        })),
      )
    } catch (err) {
      console.error('Pipeline execution failed:', err)
    } finally {
      usePipelineStore.getState().setExecuting(false)
    }
  }

  const handleStop = () => {
    usePipelineStore.getState().setExecuting(false)
  }

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'o') {
        e.preventDefault()
        handleOpen()
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [])

  return (
    <TooltipProvider>
      <div className="flex h-10 items-center border-b bg-card px-3">
        <span className="text-sm font-semibold">VisionInspect</span>

        <div className="flex-1" />

        <div className="flex items-center gap-1">
          <ToolbarButton
            icon={Play}
            tooltip="Run Pipeline"
            onClick={handleRun}
            disabled={!image || isExecuting || steps.length === 0}
          />
          <ToolbarButton
            icon={Square}
            tooltip="Stop"
            onClick={handleStop}
            disabled={!isExecuting}
          />
        </div>

        <div className="flex-1" />

        <div className="flex items-center gap-1">
          {loading ? (
            <Button variant="ghost" size="icon" className="h-7 w-7" disabled>
              <Loader2 className="h-4 w-4 animate-spin" />
            </Button>
          ) : (
            <ToolbarButton
              icon={FolderOpen}
              tooltip="Open Image (Ctrl+O)"
              onClick={handleOpen}
            />
          )}
          <ToolbarButton
            icon={Save}
            tooltip="Save Project"
            onClick={() => window.dispatchEvent(new CustomEvent('app:save-project'))}
          />
          <ToolbarButton
            icon={Download}
            tooltip="Export Image"
            onClick={() => window.dispatchEvent(new CustomEvent('app:export-image'))}
          />
          <Separator orientation="vertical" className="mx-1 h-4" />
          <ToolbarButton
            icon={Settings}
            tooltip="Settings"
            onClick={() => window.dispatchEvent(new CustomEvent('app:open-settings'))}
          />
        </div>
      </div>
    </TooltipProvider>
  )
}
