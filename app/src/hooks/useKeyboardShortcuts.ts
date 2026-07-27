import { useEffect } from 'react'

interface ShortcutOptions {
  onToggleSearch: () => void
}

export function useKeyboardShortcuts({ onToggleSearch }: ShortcutOptions) {
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey

      if (mod && e.key === 'k') {
        e.preventDefault()
        onToggleSearch()
        return
      }

      if (mod && e.key === 'o') {
        e.preventDefault()
        window.dispatchEvent(new CustomEvent('app:open-image'))
        return
      }

      if (mod && e.key === 's') {
        e.preventDefault()
        window.dispatchEvent(new CustomEvent('app:save-project'))
        return
      }

      if (mod && e.shiftKey && e.key === 'z') {
        e.preventDefault()
        window.dispatchEvent(new CustomEvent('app:redo'))
        return
      }

      if (mod && e.key === 'z') {
        e.preventDefault()
        window.dispatchEvent(new CustomEvent('app:undo'))
        return
      }

      if (e.key === 'Delete' || e.key === 'Backspace') {
        const target = e.target as HTMLElement
        if (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable) return
        e.preventDefault()
        window.dispatchEvent(new CustomEvent('app:delete-selected'))
        return
      }

      if (!mod && !e.shiftKey && !e.altKey) {
        if (e.key === '1') {
          e.preventDefault()
          window.dispatchEvent(new CustomEvent('viewport:fit'))
          return
        }
        if (e.key === '0') {
          e.preventDefault()
          window.dispatchEvent(new CustomEvent('viewport:1:1'))
          return
        }
      }
    }

    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [onToggleSearch])
}
