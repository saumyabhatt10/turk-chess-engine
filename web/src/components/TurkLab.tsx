import { Chess } from 'chess.js'
import type { Key } from 'chessground/types'
import { useMemo, useState } from 'react'
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { legalDests, colorName } from '../lib/chess'
import { Board } from './Board'
import { axisTick, tooltipStyle } from './Explainer'
import { Button } from './ui'

// "Turk's lab": set up any position (play moves for both sides or pick
// one), then ask Turk to evaluate it, compare its searches, or think.

const PRESETS: [string, string][] = [
  ['Start position', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'],
  ['Italian game', 'r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4'],
  ['Hanging queen', 'rnb1kbnr/pppp1ppp/8/4p3/4P2q/8/PPPP1PPP/RNBQKBNR w KQkq - 2 3'],
  ['Horizon trap (Bxf7?)', '4k3/p4p2/8/8/2B5/8/8/4K3 w - - 0 1'],
  ['Mate in one', '6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1'],
]

interface Breakdown {
  total: number
  endgame: boolean
  sides: Record<'white' | 'black', Record<string, number>>
}
interface Compare { depth: number; rows: { search: string; move: string; score: number; nodes: number; seconds: number }[] }
interface Think {
  move: string; uci: string; score: number; depth: number; nodes: number
  per_depth: { depth: number; score: number; nodes: number; seconds: number }[]
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const data = await response.json()
  if (!response.ok) throw new Error(data.detail ?? response.statusText)
  return data as T
}

const PARTS: [string, string][] = [
  ['material', 'Material'], ['placement', 'Piece placement'], ['pawn_structure', 'Pawn structure'],
  ['king_safety', 'King safety'], ['mobility', 'Mobility'],
]

export function TurkLab() {
  const [fen, setFen] = useState(PRESETS[0][1])
  const chess = useMemo(() => new Chess(fen), [fen])
  const [breakdown, setBreakdown] = useState<Breakdown | null>(null)
  const [compare, setCompare] = useState<Compare | null>(null)
  const [think, setThink] = useState<Think | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [seconds, setSeconds] = useState(1.5)
  const [depth, setDepth] = useState(3)

  const reset = (next: string) => {
    setFen(next); setBreakdown(null); setCompare(null); setThink(null); setError(null)
  }

  const run = async <T,>(name: string, job: () => Promise<T>, done: (t: T) => void) => {
    setBusy(name); setError(null)
    try { done(await job()) } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }

  const onMove = (from: Key, to: Key) => {
    const next = new Chess(fen)
    try {
      next.move({ from, to, promotion: 'q' })
    } catch { return }
    reset(next.fen())
  }

  const arrow = think ? [{ orig: think.uci.slice(0, 2) as Key, dest: think.uci.slice(2, 4) as Key, brush: 'green' }] : []
  const breakdownData = breakdown ? PARTS.map(([key, label]) => ({
    label, value: breakdown.sides.white[key] - breakdown.sides.black[key],
  })) : []

  return (
    <div className="grid gap-5 md:grid-cols-[minmax(0,22rem)_minmax(0,1fr)] not-prose">
      <div className="space-y-3">
        <Board fen={fen} orientation="white" turnColor={colorName(chess.turn())} movableColor="both"
          dests={legalDests(chess)} onMove={onMove} autoShapes={arrow} />
        <select className="input w-full" value={PRESETS.find(([, f]) => f === fen)?.[1] ?? ''}
          onChange={(e) => e.target.value && reset(e.target.value)}>
          <option value="">Your own position (move pieces on the board)</option>
          {PRESETS.map(([name, f]) => <option key={name} value={f}>{name}</option>)}
        </select>
        <p className="text-xs text-muted">Move pieces for either side to set up a position. {chess.turn() === 'w' ? 'White' : 'Black'} to move.</p>
      </div>

      <div className="space-y-4 min-w-0">
        <div className="card space-y-3">
          <div className="flex flex-wrap gap-2 items-center">
            <Button onClick={() => run('eval', () => post<Breakdown>('/api/turk/evaluate', { fen }), setBreakdown)} disabled={!!busy}>
              {busy === 'eval' ? 'Evaluating…' : 'Evaluate'}
            </Button>
            <Button onClick={() => run('compare', () => post<Compare>('/api/turk/compare', { fen, depth }), setCompare)} disabled={!!busy}>
              {busy === 'compare' ? 'Searching 5 ways…' : `Compare searches`}
            </Button>
            <label className="text-sm text-muted flex items-center gap-1">depth
              <select className="input" value={depth} onChange={(e) => setDepth(Number(e.target.value))}>
                {[1, 2, 3].map((d) => <option key={d}>{d}</option>)}
              </select>
            </label>
          </div>
          <div className="flex flex-wrap gap-2 items-center">
            <Button variant="primary" onClick={() => run('think', () => post<Think>('/api/turk/think', { fen, seconds }), setThink)} disabled={!!busy}>
              {busy === 'think' ? 'Turk is thinking…' : 'Let Turk think'}
            </Button>
            <label className="text-sm text-muted flex items-center gap-2">for
              <input type="range" min={0.1} max={5} step={0.1} value={seconds} onChange={(e) => setSeconds(Number(e.target.value))} />
              <span className="tabular-nums text-ink w-10">{seconds.toFixed(1)}s</span>
            </label>
          </div>
          {error && <p className="text-sm text-bad">{error}</p>}
        </div>

        {breakdown && (
          <div className="card">
            <div className="flex justify-between items-baseline mb-2">
              <span className="font-semibold">Turk's evaluation: {(breakdown.total / 100).toFixed(2)}</span>
              <span className="text-xs text-muted">White minus Black, centipawns{breakdown.endgame ? ' · endgame' : ''}</span>
            </div>
            <ResponsiveContainer width="100%" height={170}>
              <BarChart data={breakdownData} layout="vertical" margin={{ left: 10, right: 20 }}>
                <XAxis type="number" tick={axisTick} stroke="var(--line)" />
                <YAxis type="category" dataKey="label" tick={axisTick} width={110} stroke="var(--line)" />
                <Tooltip {...tooltipStyle} cursor={{ fill: 'transparent' }} />
                <Bar dataKey="value" name="cp" isAnimationActive={false}>
                  {breakdownData.map((d) => <Cell key={d.label} fill={d.value >= 0 ? '#e6e2da' : '#81b64c'} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="text-xs text-muted">Light bars favour White, green bars favour Black.</p>
          </div>
        )}

        {compare && (
          <div className="card overflow-x-auto">
            <div className="font-semibold mb-2">Same position, depth {compare.depth}, five searches</div>
            <table className="table">
              <thead><tr><th>Search</th><th>Move</th><th>Score</th><th className="text-right">Positions</th><th className="text-right">Time</th></tr></thead>
              <tbody>
                {compare.rows.map((r) => (
                  <tr key={r.search} className="cursor-default">
                    <td>{r.search}</td><td className="font-semibold">{r.move}</td><td className="tabular-nums">{r.score}</td>
                    <td className="text-right tabular-nums">{r.nodes.toLocaleString()}</td>
                    <td className="text-right tabular-nums">{r.seconds.toFixed(2)}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-xs text-muted mt-2">
              Minimax and alpha-beta always agree on the score; each later step searches fewer positions.
              Quiescence can change the answer on purpose: it looks past captures at the horizon.
            </p>
          </div>
        )}

        {think && (
          <div className="card">
            <div className="font-semibold mb-2">Turk plays <span className="text-accent">{think.move}</span> after reaching depth {think.depth} ({think.nodes.toLocaleString()} positions)</div>
            <table className="table">
              <thead><tr><th>Depth</th><th className="text-right">Score</th><th className="text-right">Positions</th><th className="text-right">Time</th></tr></thead>
              <tbody>
                {think.per_depth.map((d) => (
                  <tr key={d.depth} className="cursor-default">
                    <td>{d.depth}</td><td className="text-right tabular-nums">{(d.score / 100).toFixed(2)}</td>
                    <td className="text-right tabular-nums">{d.nodes.toLocaleString()}</td>
                    <td className="text-right tabular-nums">{d.seconds.toFixed(2)}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-xs text-muted mt-2">Each depth takes several times longer than the one before: that is the exponential growth of the game tree.</p>
          </div>
        )}
      </div>
    </div>
  )
}
