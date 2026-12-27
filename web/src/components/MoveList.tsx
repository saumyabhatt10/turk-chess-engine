import { useEffect, useRef } from 'react'

interface Props {
  sans: string[]
  /** Index of the highlighted half-move (the position on the board), -1 = start. */
  current: number
  onSelect?: (ply: number) => void
  /** Optional mark after each move, e.g. the game review's "??" in red. */
  marks?: ({ symbol: string; color: string; title?: string } | null)[]
}

// The move list, two half-moves per row like chess.com / lichess.
export function MoveList({ sans, current, onSelect, marks }: Props) {
  const scroller = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const active = scroller.current?.querySelector('.move.active')
    active?.scrollIntoView({ block: 'nearest' })
  }, [current, sans.length])

  const rows = []
  for (let i = 0; i < sans.length; i += 2) {
    rows.push(
      <div key={i} className="move-row">
        <span className="move-number">{i / 2 + 1}.</span>
        {[i, i + 1].map((ply) => ply < sans.length ? (
          <button key={ply} type="button" onClick={() => onSelect?.(ply)}
            className={`move ${ply === current ? 'active' : ''}`}>
            {sans[ply]}
            {marks?.[ply] && (
              <span className="ml-1 text-xs font-bold" style={{ color: marks[ply]!.color }} title={marks[ply]!.title}>
                {marks[ply]!.symbol}
              </span>
            )}
          </button>
        ) : <span key={ply} />)}
      </div>,
    )
  }
  return (
    <div ref={scroller} className="move-list">
      {rows.length ? rows : <p className="text-muted text-sm px-3 py-2">No moves yet.</p>}
    </div>
  )
}
