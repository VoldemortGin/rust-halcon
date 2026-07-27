import { create } from 'zustand'

export type Tool = 'select' | 'pan' | 'rect-roi' | 'circle-roi' | 'polygon-roi' | 'measure'

interface ViewportState {
  zoom: number
  panX: number
  panY: number
  cursorX: number
  cursorY: number
  imageX: number
  imageY: number
  activeTool: Tool

  setZoom: (zoom: number) => void
  setPan: (x: number, y: number) => void
  setCursorPosition: (x: number, y: number) => void
  setImagePosition: (x: number, y: number) => void
  setActiveTool: (tool: Tool) => void
  resetView: () => void
}

export const useViewportStore = create<ViewportState>((set) => ({
  zoom: 1,
  panX: 0,
  panY: 0,
  cursorX: 0,
  cursorY: 0,
  imageX: 0,
  imageY: 0,
  activeTool: 'select',

  setZoom: (zoom) => set({ zoom: Math.max(0.1, Math.min(zoom, 32)) }),
  setPan: (panX, panY) => set({ panX, panY }),
  setCursorPosition: (cursorX, cursorY) => set({ cursorX, cursorY }),
  setImagePosition: (imageX, imageY) => set({ imageX, imageY }),
  setActiveTool: (activeTool) => set({ activeTool }),
  resetView: () => set({ zoom: 1, panX: 0, panY: 0 }),
}))
