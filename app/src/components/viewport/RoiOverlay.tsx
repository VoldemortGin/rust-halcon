import { useRoiStore } from '@/stores/roi-store'
import { useViewportStore } from '@/stores/viewport-store'
import type { Annotation, CircleRoi, MeasureLine, PolygonRoi, RectRoi } from '@/stores/roi-store'

export function RoiOverlay() {
  const { zoom, panX, panY } = useViewportStore()
  const annotations = useRoiStore((s) => s.annotations)
  const drawingAnnotation = useRoiStore((s) => s.drawingAnnotation)
  const selectedId = useRoiStore((s) => s.selectedId)

  const allAnnotations = drawingAnnotation
    ? [...annotations, drawingAnnotation]
    : annotations

  return (
    <svg
      className="pointer-events-none absolute inset-0 h-full w-full"
      style={{ overflow: 'visible' }}
    >
      <g transform={`translate(${panX}, ${panY}) scale(${zoom})`}>
        {allAnnotations.map((a) => (
          <AnnotationShape
            key={a.id}
            annotation={a}
            isSelected={a.id === selectedId}
            zoom={zoom}
          />
        ))}
      </g>
    </svg>
  )
}

function AnnotationShape({
  annotation,
  isSelected,
  zoom,
}: {
  annotation: Annotation
  isSelected: boolean
  zoom: number
}) {
  const strokeWidth = (isSelected ? 2 : 1.5) / zoom
  const stroke = isSelected ? 'oklch(0.624 0.206 255.5)' : '#30D158'
  const fill = 'transparent'

  switch (annotation.type) {
    case 'rect':
      return (
        <RectShape roi={annotation} stroke={stroke} strokeWidth={strokeWidth} fill={fill} />
      )
    case 'circle':
      return (
        <CircleShape roi={annotation} stroke={stroke} strokeWidth={strokeWidth} fill={fill} />
      )
    case 'polygon':
      return (
        <PolygonShape roi={annotation} stroke={stroke} strokeWidth={strokeWidth} fill={fill} />
      )
    case 'measure':
      return (
        <MeasureShape line={annotation} stroke={stroke} strokeWidth={strokeWidth} zoom={zoom} />
      )
  }
}

function RectShape({
  roi,
  stroke,
  strokeWidth,
  fill,
}: {
  roi: RectRoi
  stroke: string
  strokeWidth: number
  fill: string
}) {
  return (
    <rect
      x={roi.x}
      y={roi.y}
      width={roi.width}
      height={roi.height}
      stroke={stroke}
      strokeWidth={strokeWidth}
      fill={fill}
    />
  )
}

function CircleShape({
  roi,
  stroke,
  strokeWidth,
  fill,
}: {
  roi: CircleRoi
  stroke: string
  strokeWidth: number
  fill: string
}) {
  return (
    <circle
      cx={roi.cx}
      cy={roi.cy}
      r={roi.radius}
      stroke={stroke}
      strokeWidth={strokeWidth}
      fill={fill}
    />
  )
}

function PolygonShape({
  roi,
  stroke,
  strokeWidth,
  fill,
}: {
  roi: PolygonRoi
  stroke: string
  strokeWidth: number
  fill: string
}) {
  const pointsStr = roi.points.map((p) => `${p.x},${p.y}`).join(' ')
  return (
    <polygon points={pointsStr} stroke={stroke} strokeWidth={strokeWidth} fill={fill} />
  )
}

function MeasureShape({
  line,
  stroke,
  strokeWidth,
  zoom,
}: {
  line: MeasureLine
  stroke: string
  strokeWidth: number
  zoom: number
}) {
  const dx = line.x2 - line.x1
  const dy = line.y2 - line.y1
  const distance = Math.sqrt(dx * dx + dy * dy).toFixed(1)
  const midX = (line.x1 + line.x2) / 2
  const midY = (line.y1 + line.y2) / 2
  const endpointRadius = 3 / zoom
  const fontSize = 12 / zoom

  return (
    <g>
      <line
        x1={line.x1}
        y1={line.y1}
        x2={line.x2}
        y2={line.y2}
        stroke={stroke}
        strokeWidth={strokeWidth}
      />
      <circle cx={line.x1} cy={line.y1} r={endpointRadius} fill={stroke} />
      <circle cx={line.x2} cy={line.y2} r={endpointRadius} fill={stroke} />
      <text
        x={midX}
        y={midY}
        fill={stroke}
        fontSize={fontSize}
        textAnchor="middle"
        dominantBaseline="auto"
        dy={-fontSize * 0.5}
      >
        {distance}px
      </text>
    </g>
  )
}
