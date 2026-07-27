import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { invoke } from '@tauri-apps/api/core'

import { TooltipProvider } from '@/components/ui/tooltip'
import { useAppStore } from '@/stores/app-store'
import { usePipelineStore } from '@/stores/pipeline-store'
import { useViewportStore } from '@/stores/viewport-store'

import './index.css'
import App from './App'

if (import.meta.env.DEV) {
  Object.assign(window, {
    __stores: { app: useAppStore, pipeline: usePipelineStore, viewport: useViewportStore },
    __invoke: invoke,
  })
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <TooltipProvider>
      <App />
    </TooltipProvider>
  </StrictMode>,
)
