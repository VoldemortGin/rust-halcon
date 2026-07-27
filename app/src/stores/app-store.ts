import { create } from 'zustand'

interface ImageInfo {
  width: number
  height: number
  format: string
  dataUrl: string
  filePath: string
}

interface AppState {
  image: ImageInfo | null
  isLoading: boolean
  error: string | null

  setImage: (image: ImageInfo) => void
  setLoading: (loading: boolean) => void
  setError: (error: string | null) => void
  clearImage: () => void
}

export const useAppStore = create<AppState>((set) => ({
  image: null,
  isLoading: false,
  error: null,

  setImage: (image) => set({ image, error: null }),
  setLoading: (isLoading) => set({ isLoading }),
  setError: (error) => set({ error }),
  clearImage: () => set({ image: null }),
}))
