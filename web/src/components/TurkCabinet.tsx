import { useEffect, useRef, useState } from 'react'

// Easter egg: the original Mechanical Turk (1770) was a chess "automaton"
// with a human master hidden inside. Ours opens its doors to show...
// only gears. Purely decorative: it touches nothing else on the page.
//
// Triggers: typing "turk" (not while typing in a text box), the Konami
// code, or clicking the site logo 7 times quickly (see App.tsx).

const KONAMI = ['ArrowUp', 'ArrowUp', 'ArrowDown', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ArrowLeft', 'ArrowRight', 'b', 'a']

export function useTurkEasterEgg() {
  const [open, setOpen] = useState(false)
  const keys = useRef<string[]>([])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement
      if (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable) return
      keys.current = [...keys.current, event.key.length === 1 ? event.key.toLowerCase() : event.key].slice(-KONAMI.length)
      const typed = keys.current.filter((k) => k.length === 1).join('')
      if (typed.endsWith('turk') || keys.current.join() === KONAMI.join()) {
        keys.current = []
        setOpen(true)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return [open, setOpen] as const
}

function Gear({ x, y, r, teeth, reverse }: { x: number; y: number; r: number; teeth: number; reverse?: boolean }) {
  const points = []
  for (let i = 0; i < teeth * 2; i++) {
    const angle = (Math.PI * i) / teeth
    const radius = i % 2 === 0 ? r : r * 0.8
    points.push(`${x + radius * Math.cos(angle)},${y + radius * Math.sin(angle)}`)
  }
  return (
    <g className={`gear ${reverse ? 'reverse' : ''}`} style={{ transformOrigin: `${x}px ${y}px` }}>
      <polygon points={points.join(' ')} fill="#b08a3e" stroke="#6e5420" strokeWidth={1.5} />
      <circle cx={x} cy={y} r={r * 0.3} fill="#3a2a12" />
    </g>
  )
}

export function TurkCabinet({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="egg-backdrop" onClick={onClose} role="dialog" aria-label="The Mechanical Turk">
      <div className="egg-box" onClick={(e) => e.stopPropagation()}>
        <svg viewBox="0 0 320 220" className="w-full max-w-sm mx-auto">
          {/* the cabinet's inside */}
          <rect x={40} y={30} width={240} height={150} rx={6} fill="#24170b" />
          <Gear x={110} y={90} r={34} teeth={10} />
          <Gear x={163} y={120} r={24} teeth={8} reverse />
          <Gear x={215} y={85} r={30} teeth={9} reverse />
          <Gear x={210} y={145} r={18} teeth={7} />
          <rect x={72} y={148} width={110} height={22} rx={3} fill="#f1e6c8" transform="rotate(-4 127 159)" />
          <text x={127} y={163} textAnchor="middle" fontSize={9} fill="#3a2a12" transform="rotate(-4 127 159)" fontStyle="italic">
            No one in here. Probably.
          </text>
          {/* doors */}
          <g className="egg-door left"><rect x={40} y={30} width={120} height={150} fill="#7a4a22" stroke="#4a2c12" strokeWidth={3} /><circle cx={150} cy={105} r={4} fill="#d6b25e" /></g>
          <g className="egg-door right"><rect x={160} y={30} width={120} height={150} fill="#7a4a22" stroke="#4a2c12" strokeWidth={3} /><circle cx={170} cy={105} r={4} fill="#d6b25e" /></g>
          {/* frame, chessboard on top, legs */}
          <rect x={36} y={26} width={248} height={158} rx={6} fill="none" stroke="#3a2210" strokeWidth={6} />
          {Array.from({ length: 8 }, (_, i) => (
            <rect key={i} x={120 + i * 10} y={16} width={10} height={10} fill={i % 2 ? '#769656' : '#eeeed2'} />
          ))}
          <rect x={50} y={184} width={10} height={24} fill="#3a2210" />
          <rect x={260} y={184} width={10} height={24} fill="#3a2210" />
        </svg>
        <h2 className="text-xl font-bold mt-3">The cabinet is empty.</h2>
        <p className="text-sm text-muted mt-2 leading-relaxed">
          The original Mechanical Turk, built by Wolfgang von Kempelen in 1770, toured Europe beating players
          reportedly including Napoleon and Benjamin Franklin, while a human chess master hid inside working the arm.
        </p>
        <p className="text-sm mt-2"><strong className="text-accent">Turk (this one) is 100% code.</strong></p>
        <button type="button" className="btn btn-secondary mt-4" onClick={onClose}>Close the doors</button>
      </div>
    </div>
  )
}
