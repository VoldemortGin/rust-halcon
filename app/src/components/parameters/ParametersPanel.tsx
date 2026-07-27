import { useState } from 'react'

import { ScrollArea } from '@/components/ui/scroll-area'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { useAppStore } from '@/stores/app-store'
import { usePipelineStore } from '@/stores/pipeline-store'

type Tab = 'parameters' | 'info'

interface SliderControlProps {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (v: number) => void
}

function SliderControl({ label, value, min, max, step, onChange }: SliderControlProps) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-xs text-muted-foreground">{label}</span>
        <span className="text-xs font-mono tabular-nums">{value}</span>
      </div>
      <Slider
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={(vals) => onChange(vals[0])}
      />
    </div>
  )
}

interface SelectControlProps {
  label: string
  value: string
  options: string[]
  onChange: (v: string) => void
}

function SelectControl({ label, value, options, onChange }: SelectControlProps) {
  return (
    <div className="space-y-1.5">
      <span className="text-xs text-muted-foreground">{label}</span>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger size="sm" className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {options.map((opt) => (
            <SelectItem key={opt} value={opt}>
              {opt}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

function StepParamControls({
  op,
  params,
  onUpdate,
}: {
  op: string
  params: Record<string, unknown>
  onUpdate: (p: Record<string, unknown>) => void
}) {
  switch (op) {
    case 'GaussianBlur':
      return (
        <SliderControl
          label="Sigma"
          value={(params.sigma as number) ?? 1.0}
          min={0.1}
          max={10.0}
          step={0.1}
          onChange={(v) => onUpdate({ sigma: v })}
        />
      )

    case 'MedianBlur':
    case 'MeanBlur':
      return (
        <SliderControl
          label="Radius"
          value={(params.radius as number) ?? 3}
          min={1}
          max={31}
          step={2}
          onChange={(v) => onUpdate({ radius: v })}
        />
      )

    case 'Threshold':
      return (
        <>
          <SliderControl
            label="Low"
            value={(params.low as number) ?? 0}
            min={0}
            max={255}
            step={1}
            onChange={(v) => onUpdate({ low: v })}
          />
          <SliderControl
            label="High"
            value={(params.high as number) ?? 255}
            min={0}
            max={255}
            step={1}
            onChange={(v) => onUpdate({ high: v })}
          />
        </>
      )

    case 'AdaptiveThreshold':
      return (
        <>
          <SliderControl
            label="Block Size"
            value={(params.block_size as number) ?? 11}
            min={3}
            max={99}
            step={2}
            onChange={(v) => onUpdate({ block_size: v })}
          />
          <SliderControl
            label="C"
            value={(params.c as number) ?? 0}
            min={-20}
            max={20}
            step={1}
            onChange={(v) => onUpdate({ c: v })}
          />
        </>
      )

    case 'Dilate':
    case 'Erode':
    case 'Opening':
    case 'Closing':
      return (
        <>
          <SliderControl
            label="Radius"
            value={(params.radius as number) ?? 3}
            min={1}
            max={31}
            step={2}
            onChange={(v) => onUpdate({ radius: v })}
          />
          <SliderControl
            label="Iterations"
            value={(params.iterations as number) ?? 1}
            min={1}
            max={10}
            step={1}
            onChange={(v) => onUpdate({ iterations: v })}
          />
        </>
      )

    case 'Canny':
      return (
        <>
          <SliderControl
            label="Low Threshold"
            value={(params.low_threshold as number) ?? 50}
            min={0}
            max={500}
            step={1}
            onChange={(v) => onUpdate({ low_threshold: v })}
          />
          <SliderControl
            label="High Threshold"
            value={(params.high_threshold as number) ?? 150}
            min={0}
            max={500}
            step={1}
            onChange={(v) => onUpdate({ high_threshold: v })}
          />
        </>
      )

    case 'Sobel':
      return (
        <>
          <SliderControl
            label="dx"
            value={(params.dx as number) ?? 1}
            min={0}
            max={3}
            step={1}
            onChange={(v) => onUpdate({ dx: v })}
          />
          <SliderControl
            label="dy"
            value={(params.dy as number) ?? 0}
            min={0}
            max={3}
            step={1}
            onChange={(v) => onUpdate({ dy: v })}
          />
        </>
      )

    case 'ScaleImage':
      return (
        <>
          <SliderControl
            label="Scale"
            value={(params.scale as number) ?? 1.0}
            min={0.01}
            max={5.0}
            step={0.01}
            onChange={(v) => onUpdate({ scale: v })}
          />
          <SliderControl
            label="Offset"
            value={(params.offset as number) ?? 0}
            min={-255}
            max={255}
            step={1}
            onChange={(v) => onUpdate({ offset: v })}
          />
        </>
      )

    case 'SelectShape':
      return (
        <>
          <SelectControl
            label="Feature"
            value={(params.feature as string) ?? 'Area'}
            options={['Area', 'Width', 'Height']}
            onChange={(v) => onUpdate({ feature: v })}
          />
          <SliderControl
            label="Min"
            value={(params.min as number) ?? 0}
            min={0}
            max={100000}
            step={1}
            onChange={(v) => onUpdate({ min: v })}
          />
          <SliderControl
            label="Max"
            value={(params.max as number) ?? 100000}
            min={0}
            max={100000}
            step={1}
            onChange={(v) => onUpdate({ max: v })}
          />
        </>
      )

    default:
      return (
        <p className="text-xs text-muted-foreground">No parameters</p>
      )
  }
}

function InfoTab() {
  const image = useAppStore((s) => s.image)

  if (!image) {
    return (
      <p className="text-xs text-muted-foreground">No image loaded</p>
    )
  }

  return (
    <div className="space-y-2 text-xs">
      <div className="flex justify-between">
        <span className="text-muted-foreground">Dimensions</span>
        <span>
          {image.width} x {image.height}
        </span>
      </div>
      <div className="flex justify-between">
        <span className="text-muted-foreground">Format</span>
        <span>{image.format}</span>
      </div>
      <div className="flex flex-col gap-0.5">
        <span className="text-muted-foreground">Path</span>
        <span className="break-all">{image.filePath}</span>
      </div>
    </div>
  )
}

function ParametersTab() {
  const selectedStepId = usePipelineStore((s) => s.selectedStepId)
  const steps = usePipelineStore((s) => s.steps)
  const updateStepParams = usePipelineStore((s) => s.updateStepParams)

  const selectedStep = steps.find((s) => s.id === selectedStepId)

  if (!selectedStep) {
    return (
      <p className="text-xs text-muted-foreground">Select a pipeline step</p>
    )
  }

  return (
    <div className="space-y-3">
      <div className="rounded bg-muted/50 px-2 py-1">
        <span className="text-xs font-medium">{selectedStep.op}</span>
      </div>
      <StepParamControls
        op={selectedStep.op}
        params={selectedStep.params}
        onUpdate={(p) => updateStepParams(selectedStep.id, p)}
      />
    </div>
  )
}

export function ParametersPanel() {
  const [tab, setTab] = useState<Tab>('parameters')

  return (
    <div className="flex w-60 flex-col">
      <div className="flex gap-1 px-3 py-2">
        <button
          onClick={() => setTab('parameters')}
          className={`text-xs font-semibold uppercase tracking-wider px-2 py-0.5 rounded ${
            tab === 'parameters'
              ? 'bg-muted text-foreground'
              : 'text-muted-foreground hover:text-foreground'
          }`}
        >
          Parameters
        </button>
        <button
          onClick={() => setTab('info')}
          className={`text-xs font-semibold uppercase tracking-wider px-2 py-0.5 rounded ${
            tab === 'info'
              ? 'bg-muted text-foreground'
              : 'text-muted-foreground hover:text-foreground'
          }`}
        >
          Info
        </button>
      </div>
      <ScrollArea className="flex-1">
        <div className="px-3 py-1">
          {tab === 'parameters' ? <ParametersTab /> : <InfoTab />}
        </div>
      </ScrollArea>
    </div>
  )
}
