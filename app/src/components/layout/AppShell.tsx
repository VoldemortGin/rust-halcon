import { useCallback, useEffect, useState } from 'react'

import { invoke } from '@tauri-apps/api/core'

import { BottomToolbar } from '@/components/bottom-toolbar/BottomToolbar'
import { ParametersPanel } from '@/components/parameters/ParametersPanel'
import { SettingsDialog } from '@/components/settings/SettingsDialog'
import { PipelineSidebar } from '@/components/sidebar/PipelineSidebar'
import { StatusBar } from '@/components/status-bar/StatusBar'
import { Toolbar } from '@/components/toolbar/Toolbar'
import { SearchDialog } from '@/components/toolbar/SearchDialog'
import { ImageCanvas } from '@/components/viewport/ImageCanvas'
import { Separator } from '@/components/ui/separator'
import { useKeyboardShortcuts } from '@/hooks/useKeyboardShortcuts'
import { usePipelineStore } from '@/stores/pipeline-store'
import { useRoiStore } from '@/stores/roi-store'

export function AppShell() {
  const [searchOpen, setSearchOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)

  const onToggleSearch = useCallback(() => {
    setSearchOpen((prev) => !prev)
  }, [])

  useKeyboardShortcuts({ onToggleSearch })

  useEffect(() => {
    const handleOpenSettings = () => setSettingsOpen(true)

    const handleDeleteSelected = async () => {
      const roiState = useRoiStore.getState()
      if (roiState.selectedId) {
        roiState.removeAnnotation(roiState.selectedId)
        return
      }

      const pipelineState = usePipelineStore.getState()
      if (pipelineState.selectedStepId) {
        try {
          await invoke('remove_pipeline_step', { stepId: pipelineState.selectedStepId })
          const pipeline = await invoke<{
            steps: { id: string; op: string; params: Record<string, unknown> }[]
          }>('get_pipeline')
          pipelineState.setSteps(pipeline.steps)
          pipelineState.selectStep(null)
        } catch (err) {
          console.error('Failed to remove step:', err)
        }
      }
    }

    window.addEventListener('app:open-settings', handleOpenSettings)
    window.addEventListener('app:delete-selected', handleDeleteSelected)
    return () => {
      window.removeEventListener('app:open-settings', handleOpenSettings)
      window.removeEventListener('app:delete-selected', handleDeleteSelected)
    }
  }, [])

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-background text-foreground">
      <Toolbar />
      <div className="flex flex-1 overflow-hidden">
        <PipelineSidebar />
        <Separator orientation="vertical" />
        <ImageCanvas />
        <Separator orientation="vertical" />
        <ParametersPanel />
      </div>
      <BottomToolbar />
      <StatusBar />
      <SearchDialog open={searchOpen} onOpenChange={setSearchOpen} />
      <SettingsDialog open={settingsOpen} onOpenChange={setSettingsOpen} />
    </div>
  )
}
