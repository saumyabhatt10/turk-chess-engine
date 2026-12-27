import { useEffect, useState } from 'react'

// Small on/off settings remembered in this browser (e.g. "show the
// eval bar"). If storage is unavailable they still work, they just
// aren't remembered.
export function useSetting<T>(key: string, initial: T) {
  const [value, setValue] = useState<T>(() => {
    try {
      const stored = localStorage.getItem('turk.' + key)
      return stored === null ? initial : (JSON.parse(stored) as T)
    } catch {
      return initial
    }
  })
  useEffect(() => {
    try { localStorage.setItem('turk.' + key, JSON.stringify(value)) } catch { /* ignore */ }
  }, [key, value])
  return [value, setValue] as const
}
