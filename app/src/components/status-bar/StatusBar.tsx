import { useEffect, useState } from 'react'

import { invoke } from '@tauri-apps/api/core'

import { Separator } from '@/components/ui/separator'
import { useAppStore } from '@/stores/app-store'
import { usePipelineStore } from '@/stores/pipeline-store'
import { useViewportStore } from '@/stores/viewport-store'

interface SystemInfo {
  cpu_usage: number
  memory_used_mb: number
  memory_total_mb: number
}

export function StatusBar() {
  const image = useAppStore((s) => s.image)
  const zoom = useViewportStore((s) => s.zoom)
  const steps = usePipelineStore((s) => s.steps)
  const totalDurationMs = usePipelineStore((s) => s.totalDurationMs)
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null)
  const [time, setTime] = useState(() => new Date())

  useEffect(() => {
    const id = setInterval(() => {
      invoke<SystemInfo>('get_system_info')
        .then(setSystemInfo)
        .catch(() => {})
    }, 2000)
    invoke<SystemInfo>('get_system_info')
      .then(setSystemInfo)
      .catch(() => {})
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    const id = setInterval(() => setTime(new Date()), 1000)
    return () => clearInterval(id)
  }, [])

  const clock = time.toLocaleTimeString('en-GB', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })

  return (
    <div className="flex h-6 items-center justify-between border-t bg-card px-2 text-[11px] text-muted-foreground">
      <div className="flex items-center gap-2">
        <span>{image ? `${image.width} x ${image.height}` : 'No image'}</span>
      </div>

      <Separator orientation="vertical" className="h-3" />

      <div className="flex items-center gap-2">
        {steps.length > 0 && (
          <span>
            {steps.length} step{steps.length === 1 ? '' : 's'}
          </span>
        )}
        {totalDurationMs > 0 && <span>Pipeline: {totalDurationMs.toFixed(1)}ms</span>}
      </div>

      <Separator orientation="vertical" className="h-3" />

      <div className="flex items-center gap-2">
        {systemInfo && (
          <>
            <span>CPU: {systemInfo.cpu_usage.toFixed(0)}%</span>
            <span>
              RAM: {systemInfo.memory_used_mb}/{systemInfo.memory_total_mb} MB
            </span>
          </>
        )}
      </div>

      <Separator orientation="vertical" className="h-3" />

      <div className="flex items-center gap-2">
        <span>{clock}</span>
        <span>{Math.round(zoom * 100)}%</span>
      </div>
    </div>
  )
}
