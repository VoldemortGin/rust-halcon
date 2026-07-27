import { MousePointer2, Hand, Square, Circle, Pentagon, Ruler } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import { useViewportStore, type Tool } from '@/stores/viewport-store'

const tools: { tool: Tool; icon: typeof MousePointer2; label: string }[] = [
  { tool: 'select', icon: MousePointer2, label: 'Select' },
  { tool: 'pan', icon: Hand, label: 'Pan' },
  { tool: 'rect-roi', icon: Square, label: 'Rectangle ROI' },
  { tool: 'circle-roi', icon: Circle, label: 'Circle ROI' },
  { tool: 'polygon-roi', icon: Pentagon, label: 'Polygon ROI' },
  { tool: 'measure', icon: Ruler, label: 'Measure' },
]

export function BottomToolbar() {
  const activeTool = useViewportStore((s) => s.activeTool)
  const setActiveTool = useViewportStore((s) => s.setActiveTool)

  return (
    <div className="flex h-8 items-center justify-center border-t bg-card">
      <TooltipProvider>
        <div className="flex items-center gap-0.5">
          {tools.map(({ tool, icon: Icon, label }) => (
            <Tooltip key={tool}>
              <TooltipTrigger asChild>
                <Button
                  variant={activeTool === tool ? 'default' : 'ghost'}
                  size="icon-xs"
                  onClick={() => setActiveTool(tool)}
                >
                  <Icon className="h-3.5 w-3.5" />
                </Button>
              </TooltipTrigger>
              <TooltipContent side="top">{label}</TooltipContent>
            </Tooltip>
          ))}
        </div>
      </TooltipProvider>
    </div>
  )
}
