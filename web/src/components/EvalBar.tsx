import type { Evaluation } from '../lib/stockfish'

// Lichess's conversion from centipawns to White's winning chances,
// the same formula elo/features.py uses for accuracy.
export function winPercent(cp: number) {
  return 50 + 50 * (2 / (1 + Math.exp(-0.00368208 * cp)) - 1)
}

export function evalText(e: Evaluation) {
  if (e.mate !== null) return e.mate === 0 ? '#' : `M${Math.abs(e.mate)}`
  const pawns = Math.abs(e.cp) / 100
  return pawns >= 10 ? pawns.toFixed(0) : pawns.toFixed(1)
}

interface Props {
  evaluation: Evaluation | null
  flipped: boolean          // Black at the bottom
  thinking?: boolean
}

// The vertical bar beside the board: White's share grows from White's side.
export function EvalBar({ evaluation, flipped, thinking }: Props) {
  const white = evaluation ? winPercent(evaluation.cp) : 50
  const whiteAhead = !evaluation || evaluation.cp >= 0
  const label = evaluation ? evalText(evaluation) : '0.0'
  return (
    <div className={`eval-bar ${flipped ? 'flipped' : ''}`} title="Stockfish evaluation">
      <div className="eval-white" style={{ height: `${white}%` }} />
      <span className={`eval-label ${whiteAhead ? 'at-white' : 'at-black'}`}>
        {label}
      </span>
      {thinking && <span className="eval-thinking" />}
    </div>
  )
}
