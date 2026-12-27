import { Chess } from 'chess.js'
import { winPercent } from '../components/EvalBar'
import type { Evaluation } from './stockfish'

// Game review: label every move and summarise each player, from
// Stockfish's evaluation before and after the move.
//
// Everything is measured as the drop in the mover's WINNING CHANCES
// (lichess's win% formula, the same one elo/features.py uses), so the
// review and the Elo model agree on what a mistake is:
//
//   Forced      the only legal move
//   Best        the move Stockfish itself picked
//   Excellent   loses less than 2% winning chances
//   Good        less than 5%
//   Inaccuracy  5% or more     (lichess's ?!  = features.annotation_glyph)
//   Mistake     10% or more    (lichess's ?)
//   Blunder     15% or more    (lichess's ??)
//
// Per-move accuracy and ACPL also use features.py's formulas.

export const REVIEW_DEPTH = 18

export type Label = 'Forced' | 'Best' | 'Excellent' | 'Good' | 'Inaccuracy' | 'Mistake' | 'Blunder'

export const LABELS: { label: Label; symbol: string; color: string }[] = [
  { label: 'Best', symbol: '★', color: '#81b64c' },
  { label: 'Excellent', symbol: '!', color: '#96bc4b' },
  { label: 'Good', symbol: '✓', color: '#95b776' },
  { label: 'Forced', symbol: '□', color: '#9b968e' },
  { label: 'Inaccuracy', symbol: '?!', color: '#f0c15c' },
  { label: 'Mistake', symbol: '?', color: '#e6912c' },
  { label: 'Blunder', symbol: '??', color: '#ca3431' },
]
export const labelInfo = (label: Label) => LABELS.find((l) => l.label === label)!

/** What the browser's Stockfish found in one position (saved with the game). */
export interface PositionEval {
  cp: number
  mate: number | null
  best: string | null
  pv: string[]
}

export interface ReviewedMove {
  ply: number
  san: string
  uci: string
  color: 'w' | 'b'
  label: Label
  before: PositionEval        // position before the move
  after: PositionEval         // position after it
  winDrop: number             // mover's lost winning chances, 0-100
  cpLoss: number              // centipawns lost (capped evals), like features.py
  accuracy: number            // lichess per-move accuracy, 0-100
  bestSan: string | null      // Stockfish's choice in the position before
  explanation: string
}

export interface PlayerSummary {
  accuracy: number
  acpl: number
  counts: Record<Label, number>
}

const PIECE_NAMES: Record<string, string> = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' }

function moveAccuracy(winBefore: number, winAfter: number) {
  const drop = Math.max(0, winBefore - winAfter)
  return Math.max(0, Math.min(100, 103.1668 * Math.exp(-0.04354 * drop) - 3.1669))
}

function labelFor(drop: number, isBest: boolean, forced: boolean): Label {
  if (forced) return 'Forced'
  if (isBest) return 'Best'
  if (drop >= 15) return 'Blunder'
  if (drop >= 10) return 'Mistake'
  if (drop >= 5) return 'Inaccuracy'
  if (drop >= 2) return 'Good'
  return 'Excellent'
}

function sanOf(fen: string, uci: string | null | undefined) {
  if (!uci) return null
  try {
    return new Chess(fen).move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] }).san
  } catch {
    return null
  }
}

export function evalText(e: { cp: number; mate: number | null }) {
  if (e.mate !== null) return e.mate === 0 ? '#' : `${e.mate > 0 ? '' : '-'}M${Math.abs(e.mate)}`
  return `${e.cp > 0 ? '+' : ''}${(e.cp / 100).toFixed(2)}`
}

/**
 * One factual sentence, built only from Stockfish's lines: what the
 * opponent's best reply does, or which mate was allowed / missed.
 */
function explain(move: Omit<ReviewedMove, 'explanation'>, fenAfter: string): string {
  const side = move.color === 'w' ? 1 : -1
  const opponent = move.color === 'w' ? 'Black' : 'White'
  const { label, after, before, bestSan } = move
  if (label === 'Forced') return 'The only legal move.'
  if (label === 'Best') return `${move.san} is the engine's top choice.`

  const mateFor = (e: PositionEval) => (e.mate !== null && e.mate * side < 0 ? Math.abs(e.mate) : null)
  const mateAgainst = mateFor(after)
  const hadMate = before.mate !== null && before.mate * side > 0 && !(after.mate !== null && after.mate * side > 0)
  const better = bestSan ? ` Best was ${bestSan} (${evalText(before)}).` : ''

  if (hadMate) return `Misses a forced mate in ${Math.abs(before.mate!)}.${better}`
  if (mateAgainst !== null && mateFor(before) === null) {   // a new mate against the mover
    const reply = sanOf(fenAfter, after.best)
    return `Allows ${opponent} to force mate in ${mateAgainst}${reply ? `, starting with ${reply}` : ''}.${better}`
  }
  if (label === 'Excellent' || label === 'Good') {
    return `${label === 'Excellent' ? 'Nearly as good as' : 'A reasonable move; the engine preferred'} ${bestSan ?? 'its top choice'}.`
  }

  const replyUci = after.best
  const reply = sanOf(fenAfter, replyUci)
  if (reply && replyUci) {
    const captured = new Chess(fenAfter).get(replyUci.slice(2, 4) as never)
    const takes = captured ? `, taking the ${PIECE_NAMES[captured.type]} on ${replyUci.slice(2, 4)}` : ''
    return `${opponent}'s best reply is ${reply}${takes}.${better}`
  }
  return better.trim() || 'Loses winning chances.'
}

/** Labels every move. `evals[i]` is the position before half-move i (evals.length = moves + 1). */
export function reviewMoves(startFen: string, sans: string[], evals: PositionEval[]): ReviewedMove[] {
  const chess = new Chess(startFen)
  const moves: ReviewedMove[] = []
  sans.forEach((san, ply) => {
    const fenBefore = chess.fen()
    const color = chess.turn()
    const forced = chess.moves().length === 1
    const played = chess.move(san)
    const fenAfter = chess.fen()
    const before = evals[ply], after = evals[ply + 1]
    const sign = color === 'w' ? 1 : -1
    const winBefore = winPercent(sign * before.cp), winAfter = winPercent(sign * after.cp)
    const winDrop = Math.max(0, winBefore - winAfter)
    const isBest = before.best !== null && played.lan === before.best
    const base = {
      ply, san: played.san, uci: played.lan, color, before, after, winDrop,
      cpLoss: Math.max(0, sign * before.cp - sign * after.cp),
      accuracy: moveAccuracy(winBefore, winAfter),
      bestSan: sanOf(fenBefore, before.best),
      label: labelFor(winDrop, isBest, forced),
    }
    moves.push({ ...base, explanation: explain(base, fenAfter) })
  })
  return moves
}

export function summarise(moves: ReviewedMove[], color: 'w' | 'b'): PlayerSummary {
  const own = moves.filter((m) => m.color === color)
  const counts = Object.fromEntries(LABELS.map((l) => [l.label, 0])) as Record<Label, number>
  own.forEach((m) => { counts[m.label] += 1 })
  const mean = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0)
  return { accuracy: mean(own.map((m) => m.accuracy)), acpl: mean(own.map((m) => m.cpLoss)), counts }
}

/** The biggest swings: mistakes and blunders, largest first. */
export function keyMoments(moves: ReviewedMove[], limit = 5) {
  return moves.filter((m) => m.label === 'Mistake' || m.label === 'Blunder')
    .sort((a, b) => b.winDrop - a.winDrop).slice(0, limit).sort((a, b) => a.ply - b.ply)
}

export function toPositionEval(e: Evaluation): PositionEval {
  return { cp: e.cp, mate: e.mate, best: e.best, pv: e.pv ?? (e.best ? [e.best] : []) }
}
