import { Maximize2, Square } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useViewportStore } from '@/stores/viewport-store'
import { useAppStore } from '@/stores/app-store'

export function OverlayControls() {
  const zoom = useViewportStore((s) => s.zoom)
  const imageX = useViewportStore((s) => s.imageX)
  const imageY = useViewportStore((s) => s.imageY)
  const image = useAppStore((s) => s.image)

  const inBounds =
    image != null &&
    imageX >= 0 &&
    imageY >= 0 &&
    imageX < image.width &&
    imageY < image.height

  return (
    <div className="absolute top-2 right-2 z-10 flex items-center gap-1 rounded bg-black/60 px-2 py-1 text-[11px] text-white">
      {inBounds && (
        <span className="mr-2 font-mono">
          {Math.floor(imageX)}, {Math.floor(imageY)}
        </span>
      )}
      <span className="font-mono">{Math.round(zoom * 100)}%</span>
      <Button
        variant="ghost"
        size="icon-xs"
        className="h-5 w-5 text-white hover:bg-white/20"
        onClick={() => window.dispatchEvent(new CustomEvent('viewport:fit'))}
        title="Fit to window"
      >
        <Maximize2 className="h-3 w-3" />
      </Button>
      <Button
        variant="ghost"
        size="icon-xs"
        className="h-5 w-5 text-white hover:bg-white/20"
        onClick={() => window.dispatchEvent(new CustomEvent('viewport:1:1'))}
        title="1:1 pixel size"
      >
        <Square className="h-3 w-3" />
      </Button>
    </div>
  )
}
