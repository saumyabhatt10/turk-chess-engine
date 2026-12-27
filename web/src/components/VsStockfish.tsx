import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar, BarChart, CartesianGrid, ErrorBar, Legend, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart,
  Tooltip, XAxis, YAxis,
} from 'recharts'
import { api, type Ladder } from '../lib/api'
import { Callout, Figure, Stats, axisTick, tooltipStyle } from './Explainer'

// "How accurate is Turk?" on the How Turk works page: Turk vs
// Stockfish on real positions (experiments/turk_vs_stockfish.py) and
// the rating ladder (experiments/ladder.py).

interface Accuracy {
  measured_at: string
  positions: number
  turk_time: number
  eval_correlation: number
  search_eval_correlation: number
  same_move_rate: number
  mean_cp_loss: number
  median_cp_loss: number
  blunder_rate: number
  mean_turk_depth: number
  minutes: number
  rows: { stockfish_eval: number; turk_eval: number }[]
}

/** The finished (or most complete) ladder with the most games. */
function pickLadder(ladders: Ladder[]) {
  return [...ladders].filter((l) => Object.keys(l.summary).length)
    .sort((a, b) => Object.values(b.summary).reduce((n, s) => n + s.games, 0)
      - Object.values(a.summary).reduce((n, s) => n + s.games, 0))[0] ?? null
}

export function VsStockfish() {
  const [accuracy, setAccuracy] = useState<Accuracy | null>(null)
  const [ladder, setLadder] = useState<Ladder | null>(null)
  useEffect(() => {
    fetch('/api/results/accuracy').then((r) => (r.ok ? r.json() : null)).then(setAccuracy).catch(() => {})
    api.ladders().then((list) => setLadder(pickLadder(list))).catch(() => {})
  }, [])

  const levels = ladder ? Object.entries(ladder.summary) : []
  const ratingData = levels.map(([level, s]) => ({
    level: `Level ${level}`,
    'Rating from results': s.rating ?? 0,
    range: [Math.max(0, (s.rating ?? 0) - (s.low ?? s.rating ?? 0)), Math.max(0, (s.high ?? s.rating ?? 0) - (s.rating ?? 0))],
    'Elo predictor (moves only)': s.predicted_turk_mean ?? 0,
  }))

  return (
    <>
      <p>
        Stockfish 18 is the strongest chess engine there is. We used it two ways: as a <strong>judge</strong> of Turk's
        evaluations and moves on real positions, and as an <strong>opponent of known rating</strong> to measure Turk's Elo.
        Both are re-runnable scripts in <code>experiments/</code>; watch or run games yourself in the{' '}
        <Link to="/arena" className="text-accent">Turk vs Stockfish arena</Link>.
      </p>

      <h3>Turk as a judge of positions</h3>
      {accuracy ? (
        <>
          <Stats items={[
            [`${accuracy.eval_correlation.toFixed(2)} → ${accuracy.search_eval_correlation.toFixed(2)}`, 'agreement with Stockfish\'s evaluation (correlation): plain → after searching'],
            [`${Math.round(accuracy.same_move_rate * 100)}%`, `same move as Stockfish (Turk ${accuracy.turk_time}s)`],
            [String(Math.round(accuracy.mean_cp_loss)), 'centipawns lost per move vs Stockfish\'s best'],
            [`${Math.round(accuracy.blunder_rate * 100)}%`, 'moves losing 2+ pawns'],
          ]} />
          <Figure
            title="Turk's evaluation vs Stockfish's, position by position"
            caption={<>{accuracy.positions} positions from real lichess games (move 5–40), measured {accuracy.measured_at}.
              Turk's plain evaluation (no search) against Stockfish at depth 14, in pawns, capped at ±10. On the diagonal = full agreement.
              The plain evaluation correlates {accuracy.eval_correlation.toFixed(2)} with Stockfish's; after Turk searches for {accuracy.turk_time}s
              ({accuracy.mean_turk_depth} half-moves deep on average) its score correlates {accuracy.search_eval_correlation.toFixed(2)}: looking ahead
              fixes most of what the static evaluation misses. Measured in {accuracy.minutes} min by experiments/turk_vs_stockfish.py.</>}
          >
            <ResponsiveContainer width="100%" height={300}>
              <ScatterChart margin={{ top: 5, right: 10, left: -10, bottom: 15 }}>
                <CartesianGrid stroke="var(--line)" />
                <XAxis type="number" dataKey="sf" domain={[-10, 10]} tick={axisTick} stroke="var(--line)"
                  label={{ value: 'Stockfish (pawns)', position: 'insideBottom', offset: -8, fill: 'var(--muted)', fontSize: 11 }} />
                <YAxis type="number" dataKey="turk" domain={[-10, 10]} tick={axisTick} stroke="var(--line)"
                  label={{ value: 'Turk', angle: -90, position: 'insideLeft', offset: 20, fill: 'var(--muted)', fontSize: 11 }} />
                <ReferenceLine segment={[{ x: -10, y: -10 }, { x: 10, y: 10 }]} stroke="var(--muted)" strokeDasharray="4 4" />
                <Tooltip {...tooltipStyle} formatter={(v) => Number(v).toFixed(2)} />
                <Scatter data={accuracy.rows.map((r) => ({ sf: r.stockfish_eval / 100, turk: r.turk_eval / 100 }))}
                  fill="#81b64c" fillOpacity={0.55} isAnimationActive={false} />
              </ScatterChart>
            </ResponsiveContainer>
          </Figure>
        </>
      ) : <p className="text-sm text-muted">(Appears once <code>experiments/turk_vs_stockfish.py</code> has been run.)</p>}

      <h3>Turk's rating, measured against Stockfish</h3>
      {ladder && levels.length ? (
        <>
          <p>
            Turk played Stockfish set to fixed ratings ({ladder.config.elos.join(', ')}), {ladder.config.games} games per pairing with
            colours alternating, Stockfish at {ladder.config.sf_time}s per move. Turk's rating is the one that best explains all of its
            results at once (maximum likelihood with Elo's own win-probability formula), with a 95% range.
            {ladder.status === 'running' && ' (This ladder is still running; numbers update as games finish.)'}
          </p>
          <div className="card overflow-x-auto my-4 not-prose">
            <table className="table">
              <thead><tr><th>Turk</th><th>Games</th><th>Rating from results</th><th>95% range</th><th>ACPL</th><th>Elo predictor says</th></tr></thead>
              <tbody>
                {levels.map(([level, s]) => (
                  <tr key={level} className="cursor-default">
                    <td className="font-semibold">Level {level}</td><td>{s.games}</td>
                    <td className="font-bold tabular-nums">{s.rating ?? '–'}</td>
                    <td className="tabular-nums text-muted">{s.low ?? '?'}–{s.high ?? '?'}</td>
                    <td className="tabular-nums">{s.turk_acpl ?? '–'}</td>
                    <td className="tabular-nums">{s.predicted_turk_mean ?? '–'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Figure
            title="Two ways to rate Turk"
            caption="Green: the rating implied by Turk's results against Stockfish (with its 95% range). Light: what our Elo predictor estimates from Turk's moves in the same games. These ladder games have no clock, so the predictor sees move quality only."
          >
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={ratingData} margin={{ top: 5, right: 10, left: -5, bottom: 5 }}>
                <CartesianGrid stroke="var(--line)" vertical={false} />
                <XAxis dataKey="level" tick={axisTick} stroke="var(--line)" />
                <YAxis tick={axisTick} stroke="var(--line)" domain={[0, 'auto']} />
                <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="Rating from results" fill="#81b64c" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  <ErrorBar dataKey="range" stroke="var(--ink)" width={6} />
                </Bar>
                <Bar dataKey="Elo predictor (moves only)" fill="#e6e2da" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </Figure>
          <Callout>
            <strong>Caveats.</strong> A few games per pairing gives wide ranges; more games narrow them. Stockfish's rating limiter is
            calibrated by its authors at longer time controls, so at {ladder.config.sf_time}s a move it may play somewhat differently from
            its nominal rating. And our Elo predictor was trained on humans: it judges an engine by human standards (see{' '}
            <Link to="/how-elo#limits" className="text-accent">its limitations</Link>).
          </Callout>
        </>
      ) : <p className="text-sm text-muted">(Appears once a ladder has been run in the <Link to="/arena" className="text-accent">arena</Link>.)</p>}
    </>
  )
}
