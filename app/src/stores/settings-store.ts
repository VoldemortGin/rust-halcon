import { create } from 'zustand'

interface SettingsState {
  projectName: string
  autoExecute: boolean
  debounceMs: number

  setProjectName: (name: string) => void
  setAutoExecute: (auto: boolean) => void
  setDebounceMs: (ms: number) => void
}

export const useSettingsStore = create<SettingsState>((set) => ({
  projectName: 'Untitled',
  autoExecute: false,
  debounceMs: 200,

  setProjectName: (projectName) => set({ projectName }),
  setAutoExecute: (autoExecute) => set({ autoExecute }),
  setDebounceMs: (debounceMs) => set({ debounceMs }),
}))
