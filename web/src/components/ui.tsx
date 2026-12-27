import type { ReactNode } from 'react'

// Small shared building blocks.

export function Toggle({ label, on, onChange }: { label: string; on: boolean; onChange: (on: boolean) => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      onClick={() => onChange(!on)}
      className="flex items-center gap-2 text-sm text-muted hover:text-ink transition-colors"
    >
      <span className={`toggle ${on ? 'on' : ''}`}><span /></span>
      {label}
    </button>
  )
}

export function Card({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <div className={`card ${className}`}>{children}</div>
}

export function Button({
  children, onClick, variant = 'secondary', disabled, className = '', title,
}: {
  children: ReactNode; onClick?: () => void; variant?: 'primary' | 'secondary' | 'ghost'
  disabled?: boolean; className?: string; title?: string
}) {
  return (
    <button type="button" title={title} disabled={disabled} onClick={onClick}
      className={`btn btn-${variant} ${className}`}>
      {children}
    </button>
  )
}

export async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    return false
  }
}

export function downloadText(filename: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/x-chess-pgn' }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}
