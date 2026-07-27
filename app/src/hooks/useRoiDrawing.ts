import { useCallback, useRef } from 'react'

import { useRoiStore } from '@/stores/roi-store'
import { useViewportStore } from '@/stores/viewport-store'

function generateId(): string {
  return Math.random().toString(36).substring(2, 10)
}

export function useRoiDrawing() {
  const startPointRef = useRef<{ x: number; y: number } | null>(null)
  const polygonPointsRef = useRef<Array<{ x: number; y: number }>>([])

  const toImageCoords = useCallback((clientX: number, clientY: number, rect: DOMRect) => {
    const { zoom, panX, panY } = useViewportStore.getState()
    return {
      x: (clientX - rect.left - panX) / zoom,
      y: (clientY - rect.top - panY) / zoom,
    }
  }, [])

  const handleMouseDown = useCallback(
    (e: React.MouseEvent<HTMLDivElement>, rect: DOMRect) => {
      const tool = useViewportStore.getState().activeTool
      if (tool === 'select' || tool === 'pan') return false

      const pt = toImageCoords(e.clientX, e.clientY, rect)

      if (tool === 'polygon-roi') {
        if (polygonPointsRef.current.length === 0) {
          polygonPointsRef.current = [pt]
          useRoiStore.getState().setDrawingAnnotation({
            type: 'polygon',
            id: generateId(),
            points: [pt],
          })
        } else {
          polygonPointsRef.current.push(pt)
          useRoiStore.getState().setDrawingAnnotation({
            type: 'polygon',
            id: 'drawing',
            points: [...polygonPointsRef.current],
          })
        }
        return true
      }

      startPointRef.current = pt
      return true
    },
    [toImageCoords],
  )

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLDivElement>, rect: DOMRect) => {
      const tool = useViewportStore.getState().activeTool
      if (!startPointRef.current && tool !== 'polygon-roi') return

      const pt = toImageCoords(e.clientX, e.clientY, rect)
      const start = startPointRef.current

      if (tool === 'polygon-roi' && polygonPointsRef.current.length > 0) {
        useRoiStore.getState().setDrawingAnnotation({
          type: 'polygon',
          id: 'drawing',
          points: [...polygonPointsRef.current, pt],
        })
        return
      }

      if (!start) return

      switch (tool) {
        case 'rect-roi':
          useRoiStore.getState().setDrawingAnnotation({
            type: 'rect',
            id: 'drawing',
            x: Math.min(start.x, pt.x),
            y: Math.min(start.y, pt.y),
            width: Math.abs(pt.x - start.x),
            height: Math.abs(pt.y - start.y),
          })
          break
        case 'circle-roi': {
          const dx = pt.x - start.x
          const dy = pt.y - start.y
          useRoiStore.getState().setDrawingAnnotation({
            type: 'circle',
            id: 'drawing',
            cx: start.x,
            cy: start.y,
            radius: Math.sqrt(dx * dx + dy * dy),
          })
          break
        }
        case 'measure':
          useRoiStore.getState().setDrawingAnnotation({
            type: 'measure',
            id: 'drawing',
            x1: start.x,
            y1: start.y,
            x2: pt.x,
            y2: pt.y,
          })
          break
      }
    },
    [toImageCoords],
  )

  const handleMouseUp = useCallback(() => {
    const tool = useViewportStore.getState().activeTool
    if (tool === 'polygon-roi') return

    const drawing = useRoiStore.getState().drawingAnnotation
    if (drawing) {
      useRoiStore.getState().addAnnotation({ ...drawing, id: generateId() })
    }
    startPointRef.current = null
  }, [])

  const handleDoubleClick = useCallback(() => {
    const tool = useViewportStore.getState().activeTool
    if (tool === 'polygon-roi' && polygonPointsRef.current.length >= 3) {
      useRoiStore.getState().addAnnotation({
        type: 'polygon',
        id: generateId(),
        points: [...polygonPointsRef.current],
      })
      polygonPointsRef.current = []
    }
  }, [])

  return { handleMouseDown, handleMouseMove, handleMouseUp, handleDoubleClick }
}
