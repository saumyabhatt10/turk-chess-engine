import { Chess, SQUARES, type Move } from 'chess.js'
import type { Color, Dests, Key } from 'chessground/types'
import type { Result } from './api'

export const colorName = (c: 'w' | 'b'): Color => (c === 'w' ? 'white' : 'black')

/** Legal destinations of every piece, in chessground's format. */
export function legalDests(chess: Chess): Dests {
  const dests: Dests = new Map()
  for (const square of SQUARES) {
    const moves = chess.moves({ square, verbose: true })
    if (moves.length) dests.set(square as Key, moves.map((m) => m.to as Key))
  }
  return dests
}

export function isPromotion(chess: Chess, from: string, to: string) {
  const piece = chess.get(from as never)
  return piece?.type === 'p' && (to[1] === '8' || to[1] === '1')
}

/** The game's end on the board, if it has ended. */
export function boardOutcome(chess: Chess): { result: Result; reason: string } | null {
  if (chess.isCheckmate()) {
    return { result: chess.turn() === 'w' ? '0-1' : '1-0', reason: 'checkmate' }
  }
  if (chess.isStalemate()) return { result: '1/2-1/2', reason: 'stalemate' }
  if (chess.isInsufficientMaterial()) return { result: '1/2-1/2', reason: 'insufficient material' }
  if (chess.isThreefoldRepetition()) return { result: '1/2-1/2', reason: 'threefold repetition' }
  if (chess.isDrawByFiftyMoves()) return { result: '1/2-1/2', reason: 'fifty-move rule' }
  return null
}

/**
 * Can `color` still checkmate at all? When a player runs out of time
 * and the opponent has only a king (or king + one minor piece), the
 * game is a draw instead of a loss, as on lichess / chess.com.
 */
export function canMate(chess: Chess, color: 'w' | 'b') {
  const pieces = chess.board().flat().filter((p) => p && p.color === color && p.type !== 'k')
  if (pieces.length === 0) return false
  if (pieces.length === 1 && (pieces[0]!.type === 'n' || pieces[0]!.type === 'b')) return false
  return true
}

export type SoundName = 'move' | 'capture' | 'check' | 'castle' | 'promote'

export function soundFor(move: Move, chess: Chess): SoundName {
  if (chess.inCheck()) return 'check'
  if (move.isPromotion()) return 'promote'
  if (move.isKingsideCastle() || move.isQueensideCastle()) return 'castle'
  if (move.isCapture() || move.isEnPassant()) return 'capture'
  return 'move'
}
