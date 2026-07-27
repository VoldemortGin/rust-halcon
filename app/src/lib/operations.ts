export interface OperationDef {
  name: string
  category: string
  description: string
}

export const OPERATIONS: OperationDef[] = [
  { name: 'GaussianBlur', category: 'Preprocessing', description: 'Smooth image with Gaussian kernel' },
  { name: 'MedianBlur', category: 'Preprocessing', description: 'Reduce noise with median filter' },
  { name: 'MeanBlur', category: 'Preprocessing', description: 'Average filter for smoothing' },
  { name: 'Threshold', category: 'Threshold', description: 'Binary threshold with low/high range' },
  { name: 'OtsuThreshold', category: 'Threshold', description: 'Automatic threshold (Otsu method)' },
  { name: 'AdaptiveThreshold', category: 'Threshold', description: 'Local adaptive thresholding' },
  { name: 'Dilate', category: 'Morphology', description: 'Expand bright regions' },
  { name: 'Erode', category: 'Morphology', description: 'Shrink bright regions' },
  { name: 'Opening', category: 'Morphology', description: 'Remove small bright spots' },
  { name: 'Closing', category: 'Morphology', description: 'Fill small dark holes' },
  { name: 'Canny', category: 'Edge Detection', description: 'Detect edges (Canny algorithm)' },
  { name: 'Sobel', category: 'Edge Detection', description: 'Gradient-based edge detection' },
  { name: 'Connection', category: 'Region', description: 'Find connected components' },
  { name: 'SelectShape', category: 'Region', description: 'Filter regions by shape feature' },
  { name: 'RgbToGray', category: 'Color', description: 'Convert to grayscale' },
  { name: 'EqualizeHist', category: 'Color', description: 'Histogram equalization' },
  { name: 'InvertImage', category: 'Arithmetic', description: 'Invert pixel values' },
  { name: 'ScaleImage', category: 'Arithmetic', description: 'Scale and offset pixel values' },
]

export const OPERATION_GROUPS = (() => {
  const groups: { category: string; ops: OperationDef[] }[] = []
  const seen = new Set<string>()
  for (const op of OPERATIONS) {
    if (!seen.has(op.category)) {
      seen.add(op.category)
      groups.push({ category: op.category, ops: [] })
    }
    groups.find((g) => g.category === op.category)!.ops.push(op)
  }
  return groups
})()

export function getDefaultParams(op: string): Record<string, unknown> {
  switch (op) {
    case 'GaussianBlur': return { sigma: 1.5 }
    case 'MedianBlur': return { radius: 3 }
    case 'MeanBlur': return { radius: 3 }
    case 'Threshold': return { low: 128, high: 255 }
    case 'AdaptiveThreshold': return { block_size: 11, c: 2 }
    case 'Dilate': return { radius: 3, iterations: 1 }
    case 'Erode': return { radius: 3, iterations: 1 }
    case 'Opening': return { radius: 3, iterations: 1 }
    case 'Closing': return { radius: 3, iterations: 1 }
    case 'Canny': return { low_threshold: 50.0, high_threshold: 150.0 }
    case 'Sobel': return { dx: 1, dy: 0 }
    case 'ScaleImage': return { scale: 1.0, offset: 0.0 }
    case 'SelectShape': return { feature: 'Area', min: 100.0, max: 999999.0 }
    default: return {}
  }
}

export function formatOp(op: string): string {
  return op.replace(/([A-Z])/g, ' $1').trim()
}
