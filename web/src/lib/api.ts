// Talking to the Python server (server/app.py).

import type { PositionEval } from './review'

async function call<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, body === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`
    try {
      const data = await response.json()
      if (data.detail) message = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
    } catch { /* not JSON */ }
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

export type Result = '1-0' | '0-1' | '1/2-1/2'
export type Termination = 'Normal' | 'Time forfeit'

export interface TurkMove {
  move: string
  san: string
  score: number
  depth: number
  nodes: number
  seconds: number
  budget: number
}

export interface Reason { feature: string; label: string; points: number }

export interface PlayerStats {
  moves: number
  acpl: number | null
  accuracy: number | null
  blunder_rate: number | null
  mistake_rate: number | null
  inaccuracy_rate: number | null
  [key: string]: number | string | null
}

export interface Estimate {
  white: number
  black: number
  plies: number
  reliable: boolean
  speed: string
  average?: number
  white_stats: PlayerStats
  black_stats: PlayerStats
  white_reasons?: Reason[]
  black_reasons?: Reason[]
}

export interface PgnAnalysis extends Estimate {
  start_fen: string
  sans: string[]
  glyph_sans: string[]
  evals: number[]
  clocks: (number | null)[]
  time_control: string
  result: Result | null
  termination: Termination
  history: [number, number, number][]
  notes: string[]
  white_name?: string
  black_name?: string
  white_rating?: string
  black_rating?: string
}

export interface GameSummary {
  id: string
  played_at: string
  mode: 'turk' | 'local' | 'arena'
  white: string
  black: string
  time_control: string
  result: Result
  reason: string
  turk_level: number | null
  plies: number
  white_elo: number | null
  black_elo: number | null
}

export interface SavedGame extends GameSummary {
  termination: Termination
  sans: string[]
  ucis: string[]
  evals: (number | null)[]
  clocks: (number | null)[]
  history: [number, number, number][]
  estimate: Estimate | null
  pgn: string
  review?: { depth: number; evals: PositionEval[] }
}

export interface StockfishMove {
  move: string; san: string; depth: number | null; nodes: number | null; score: number | null; seconds: number
}

export interface LadderGame {
  level: number; stockfish_elo: number; turk_white: boolean; result: Result; turk_score: number
  plies: number; turk_depth_mean: number; seconds: number; pgn: string
  turk_acpl: number | null; turk_accuracy: number | null; predicted_turk: number; predicted_stockfish: number
}

export interface LadderLevel {
  games: number
  per_elo: Record<string, { wins: number; draws: number; losses: number; score: number; games: number }>
  rating: number | null; low: number | null; high: number | null
  turk_acpl: number | null; predicted_turk_mean: number | null
}

export interface Ladder {
  id: string
  status: 'running' | 'done' | 'stopped'
  started: string
  finished?: string
  config: { levels: number[]; elos: number[]; games: number; sf_time: number }
  total: number
  games?: LadderGame[]
  summary: Record<string, LadderLevel>
}

export type NewGame = Omit<SavedGame, 'id' | 'played_at' | 'pgn' | 'plies' | 'white_elo' | 'black_elo' | 'review'>

export const api = {
  turkMove: (body: {
    game_id: string; moves: string[]; level: number
    clock_seconds: number | null; increment: number
  }) => call<TurkMove>('/api/turk/move', body),

  predict: (body: {
    time_control: string; sans: string[]; evals: (number | null)[]
    clocks: (number | null)[]; result: Result | null; termination: Termination | null
  }) => call<Estimate>('/api/elo/predict', body),

  ratePgn: (text: string) => call<PgnAnalysis>('/api/elo/pgn', { text }),

  saveGame: (body: NewGame) => call<{ id: string; pgn: string }>('/api/games', body),

  games: () => call<GameSummary[]>('/api/games'),
  game: (id: string) => call<SavedGame>(`/api/games/${id}`),
  saveReview: (id: string, body: { depth: number; evals: PositionEval[] }) =>
    call<{ ok: boolean }>(`/api/games/${id}/review`, body),
  stockfishMove: (body: {
    game_id: string; moves: string[]; elo?: number | null; skill?: number | null
    white_clock?: number | null; black_clock?: number | null; increment?: number; movetime?: number | null
  }) => call<StockfishMove>('/api/stockfish/move', body),
  startLadder: (body: { levels: number[]; elos: number[]; games: number; sf_time: number }) =>
    call<{ id: string }>('/api/arena/ladder', body),
  ladders: () => call<Ladder[]>('/api/arena/ladders'),
  ladder: (id: string) => call<Ladder>(`/api/arena/ladder/${id}`),
  stopLadder: (id: string) => call<{ ok: boolean }>(`/api/arena/ladder/${id}/stop`, {}),
  turkThink: (fen: string, seconds: number) =>
    call<{ move: string; uci: string; score: number; depth: number; nodes: number }>('/api/turk/think', { fen, seconds }),
}
