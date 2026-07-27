import { create } from 'zustand'

export interface RectRoi {
  type: 'rect'
  id: string
  x: number
  y: number
  width: number
  height: number
}

export interface CircleRoi {
  type: 'circle'
  id: string
  cx: number
  cy: number
  radius: number
}

export interface PolygonRoi {
  type: 'polygon'
  id: string
  points: Array<{ x: number; y: number }>
}

export interface MeasureLine {
  type: 'measure'
  id: string
  x1: number
  y1: number
  x2: number
  y2: number
}

export type Roi = RectRoi | CircleRoi | PolygonRoi
export type Annotation = Roi | MeasureLine

interface RoiState {
  annotations: Annotation[]
  selectedId: string | null
  drawingAnnotation: Annotation | null

  addAnnotation: (a: Annotation) => void
  removeAnnotation: (id: string) => void
  selectAnnotation: (id: string | null) => void
  setDrawingAnnotation: (a: Annotation | null) => void
  clearAnnotations: () => void
  updateAnnotation: (id: string, update: Partial<Omit<Annotation, 'type' | 'id'>>) => void
}

export const useRoiStore = create<RoiState>((set) => ({
  annotations: [],
  selectedId: null,
  drawingAnnotation: null,

  addAnnotation: (a) =>
    set((s) => ({ annotations: [...s.annotations, a], drawingAnnotation: null })),

  removeAnnotation: (id) =>
    set((s) => ({
      annotations: s.annotations.filter((a) => a.id !== id),
      selectedId: s.selectedId === id ? null : s.selectedId,
    })),

  selectAnnotation: (selectedId) => set({ selectedId }),

  setDrawingAnnotation: (drawingAnnotation) => set({ drawingAnnotation }),

  clearAnnotations: () => set({ annotations: [], selectedId: null, drawingAnnotation: null }),

  updateAnnotation: (id, update) =>
    set((s) => ({
      annotations: s.annotations.map((a) =>
        a.id === id ? ({ ...a, ...update } as Annotation) : a,
      ),
    })),
}))
