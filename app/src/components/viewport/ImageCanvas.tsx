import { useCallback, useEffect, useRef } from 'react'
import { ImageIcon } from 'lucide-react'
import { useAppStore } from '@/stores/app-store'
import { usePipelineStore } from '@/stores/pipeline-store'
import { useViewportStore } from '@/stores/viewport-store'
import { OverlayControls } from '@/components/viewport/OverlayControls'
import { RoiOverlay } from '@/components/viewport/RoiOverlay'
import { useRoiDrawing } from '@/hooks/useRoiDrawing'

function clamp(v: number, min: number, max: number) {
  return Math.max(min, Math.min(max, v))
}

export function ImageCanvas() {
  const image = useAppStore((s) => s.image)
  const resultImage = usePipelineStore((s) => s.resultImage)
  const zoom = useViewportStore((s) => s.zoom)
  const panX = useViewportStore((s) => s.panX)
  const panY = useViewportStore((s) => s.panY)
  const setZoom = useViewportStore((s) => s.setZoom)
  const setPan = useViewportStore((s) => s.setPan)
  const setCursorPosition = useViewportStore((s) => s.setCursorPosition)
  const setImagePosition = useViewportStore((s) => s.setImagePosition)
  const activeTool = useViewportStore((s) => s.activeTool)

  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const bitmapRef = useRef<ImageBitmap | null>(null)
  const isPanningRef = useRef(false)
  const isDrawingRoiRef = useRef(false)
  const lastMouseRef = useRef({ x: 0, y: 0 })
  const spaceHeldRef = useRef(false)
  const animFrameRef = useRef<number>(0)
  const prevUrlRef = useRef<string | null>(null)

  const roiDrawing = useRoiDrawing()

  const displayUrl = resultImage || image?.dataUrl || null

  const render = useCallback(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return

    const dpr = window.devicePixelRatio || 1
    const w = canvas.clientWidth
    const h = canvas.clientHeight

    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr
      canvas.height = h * dpr
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)

    const bmp = bitmapRef.current
    if (!bmp) return

    ctx.save()
    ctx.translate(panX, panY)
    ctx.scale(zoom, zoom)

    ctx.imageSmoothingEnabled = zoom <= 1
    ctx.drawImage(bmp, 0, 0)
    ctx.restore()
  }, [zoom, panX, panY])

  const scheduleRender = useCallback(() => {
    cancelAnimationFrame(animFrameRef.current)
    animFrameRef.current = requestAnimationFrame(render)
  }, [render])

  const fitToWindow = useCallback(() => {
    const bmp = bitmapRef.current
    const container = containerRef.current
    if (!bmp || !container) return

    const padding = 20
    const cw = container.clientWidth - padding * 2
    const ch = container.clientHeight - padding * 2
    if (cw <= 0 || ch <= 0) return

    const scale = Math.min(cw / bmp.width, ch / bmp.height, 1)
    const newPanX = (container.clientWidth - bmp.width * scale) / 2
    const newPanY = (container.clientHeight - bmp.height * scale) / 2

    setZoom(scale)
    setPan(newPanX, newPanY)
  }, [setZoom, setPan])

  const zoomToOriginal = useCallback(() => {
    const bmp = bitmapRef.current
    const container = containerRef.current
    if (!bmp || !container) return

    const newPanX = (container.clientWidth - bmp.width) / 2
    const newPanY = (container.clientHeight - bmp.height) / 2

    setZoom(1)
    setPan(newPanX, newPanY)
  }, [setZoom, setPan])

  useEffect(() => {
    if (displayUrl === prevUrlRef.current) return
    prevUrlRef.current = displayUrl

    if (!displayUrl) {
      bitmapRef.current?.close()
      bitmapRef.current = null
      scheduleRender()
      return
    }

    const img = new Image()
    img.onload = () => {
      createImageBitmap(img).then((bmp) => {
        bitmapRef.current?.close()
        bitmapRef.current = bmp
        fitToWindow()
      })
    }
    img.src = displayUrl
  }, [displayUrl, fitToWindow, scheduleRender])

  useEffect(() => {
    scheduleRender()
  }, [scheduleRender])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return

    const ro = new ResizeObserver(() => {
      scheduleRender()
    })
    ro.observe(container)
    return () => ro.disconnect()
  }, [scheduleRender])

  useEffect(() => {
    const handleFit = () => fitToWindow()
    const handleOriginal = () => zoomToOriginal()

    window.addEventListener('viewport:fit', handleFit)
    window.addEventListener('viewport:1:1', handleOriginal)
    return () => {
      window.removeEventListener('viewport:fit', handleFit)
      window.removeEventListener('viewport:1:1', handleOriginal)
    }
  }, [fitToWindow, zoomToOriginal])

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Space' && !e.repeat) {
        spaceHeldRef.current = true
      }
    }
    const handleKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        spaceHeldRef.current = false
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    window.addEventListener('keyup', handleKeyUp)
    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      window.removeEventListener('keyup', handleKeyUp)
    }
  }, [])

  const handleWheel = useCallback(
    (e: React.WheelEvent<HTMLCanvasElement>) => {
      e.preventDefault()
      const canvas = canvasRef.current
      if (!canvas) return

      const rect = canvas.getBoundingClientRect()
      const mouseX = e.clientX - rect.left
      const mouseY = e.clientY - rect.top

      const factor = e.deltaY > 0 ? 0.9 : 1.1
      const currentZoom = useViewportStore.getState().zoom
      const currentPanX = useViewportStore.getState().panX
      const currentPanY = useViewportStore.getState().panY

      const newZoom = clamp(currentZoom * factor, 0.1, 32)
      const scale = newZoom / currentZoom

      const newPanX = mouseX - (mouseX - currentPanX) * scale
      const newPanY = mouseY - (mouseY - currentPanY) * scale

      setZoom(newZoom)
      setPan(newPanX, newPanY)
    },
    [setZoom, setPan],
  )

  const handleMouseDown = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const shouldPan =
        e.button === 1 ||
        (e.button === 0 && (spaceHeldRef.current || activeTool === 'pan'))

      if (shouldPan) {
        e.preventDefault()
        isPanningRef.current = true
        lastMouseRef.current = { x: e.clientX, y: e.clientY }
        return
      }

      if (e.button === 0) {
        const canvas = canvasRef.current
        if (!canvas) return
        const rect = canvas.getBoundingClientRect()
        const handled = roiDrawing.handleMouseDown(e as unknown as React.MouseEvent<HTMLDivElement>, rect)
        if (handled) {
          isDrawingRoiRef.current = true
        }
      }
    },
    [activeTool, roiDrawing],
  )

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current
      if (!canvas) return

      const rect = canvas.getBoundingClientRect()
      const mouseX = e.clientX - rect.left
      const mouseY = e.clientY - rect.top

      setCursorPosition(mouseX, mouseY)

      const currentZoom = useViewportStore.getState().zoom
      const currentPanX = useViewportStore.getState().panX
      const currentPanY = useViewportStore.getState().panY

      const imgX = (mouseX - currentPanX) / currentZoom
      const imgY = (mouseY - currentPanY) / currentZoom
      setImagePosition(imgX, imgY)

      if (isPanningRef.current) {
        const dx = e.clientX - lastMouseRef.current.x
        const dy = e.clientY - lastMouseRef.current.y
        lastMouseRef.current = { x: e.clientX, y: e.clientY }
        setPan(currentPanX + dx, currentPanY + dy)
        return
      }

      if (isDrawingRoiRef.current) {
        roiDrawing.handleMouseMove(e as unknown as React.MouseEvent<HTMLDivElement>, rect)
      }
    },
    [setCursorPosition, setImagePosition, setPan, roiDrawing],
  )

  const handleMouseUp = useCallback(() => {
    isPanningRef.current = false
    if (isDrawingRoiRef.current) {
      roiDrawing.handleMouseUp()
      isDrawingRoiRef.current = false
    }
  }, [roiDrawing])

  const handleMouseLeave = useCallback(() => {
    isPanningRef.current = false
  }, [])

  const handleDoubleClick = useCallback(() => {
    roiDrawing.handleDoubleClick()
  }, [roiDrawing])

  const cursorStyle =
    activeTool === 'pan' || isPanningRef.current ? 'grab' : 'crosshair'

  if (!displayUrl) {
    return (
      <div
        ref={containerRef}
        className="relative flex flex-1 items-center justify-center overflow-hidden bg-background"
      >
        <div className="flex flex-col items-center gap-2 text-muted-foreground">
          <ImageIcon className="h-10 w-10" />
          <span className="text-sm">Open an image to begin</span>
        </div>
      </div>
    )
  }

  return (
    <div
      ref={containerRef}
      className="relative flex flex-1 overflow-hidden bg-background"
    >
      <canvas
        ref={canvasRef}
        className="h-full w-full"
        style={{ cursor: cursorStyle }}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseLeave}
        onDoubleClick={handleDoubleClick}
        onContextMenu={(e) => e.preventDefault()}
      />
      <RoiOverlay />
      <OverlayControls />
    </div>
  )
}
