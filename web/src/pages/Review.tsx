import { Chess } from 'chess.js'
import type { DrawShape } from 'chessground/draw'
import type { Key } from 'chessground/types'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import { Board } from '../components/Board'
import { EvalBar } from '../components/EvalBar'
import { EvalChart } from '../components/EvalChart'
import { MoveList } from '../components/MoveList'
import { Button, Card } from '../components/ui'
import { api, type Estimate, type Result, type Termination } from '../lib/api'
import { colorName, legalDests } from '../lib/chess'
import {
  LABELS, REVIEW_DEPTH, evalText, keyMoments, labelInfo, reviewMoves, summarise, toPositionEval,
  type PositionEval, type ReviewedMove,
} from '../lib/review'
import { play } from '../lib/sounds'
import { stockfish, terminalEval } from '../lib/stockfish'
import { label as tcLabel } from '../lib/timeControls'
import { winPercent } from '../components/EvalBar'

// ============================================================
// Where the game comes from
// ============================================================

/** Everything the review needs; built from a saved game or a pasted one. */
export interface ReviewSource {
  id?: string                     // saved game: the analysis is cached there
  startFen: string
  sans: string[]
  clocks: (number | null)[]
  timeControl: string
  result: Result | null
  termination: Termination | null
  white: string
  black: string
  cached?: { depth: number; evals: PositionEval[] }
}

const START = new Chess().fen()

function soundForSan(san: string) {
  if (san.includes('#') || san.includes('+')) return 'check' as const
  if (san.includes('=')) return 'promote' as const
  if (san.startsWith('O-O')) return 'castle' as const
  if (san.includes('x')) return 'capture' as const
  return 'move' as const
}

// ============================================================
// Page
// ============================================================

export default function Review() {
  const { id } = useParams()
  const location = useLocation()
  const [source, setSource] = useState<ReviewSource | null>(
    (location.state as { source?: ReviewSource } | null)?.source ?? null,
  )
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!id) return
    api.game(id).then((g) => setSource({
      id: g.id, startFen: START, sans: g.sans, clocks: g.clocks, timeControl: g.time_control,
      result: g.result, termination: g.termination, white: g.white, black: g.black, cached: g.review,
    })).catch((e: Error) => setError(e.message))
  }, [id])

  if (error) return <Card className="text-bad">Could not load the game: {error}</Card>
  if (!source) {
    return id ? <p className="text-muted">Loading…</p> : (
      <Card className="max-w-xl mx-auto text-center py-10">
        <h1 className="text-xl font-bold mb-2">Game review</h1>
        <p className="text-muted mb-4">Pick a game from My games, or paste one into the Elo predictor, then press "Review game".</p>
        <div className="flex justify-center gap-2">
          <Link to="/games" className="btn btn-primary">My games</Link>
          <Link to="/elo" className="btn btn-secondary">Elo predictor</Link>
        </div>
      </Card>
    )
  }
  return <Analysis key={source.id ?? source.sans.join()} source={source} />
}

// ============================================================
// Analysing (Stockfish in the browser, one position at a time)
// ============================================================

function useAnalysis(source: ReviewSource) {
  const usable = source.cached && source.cached.depth >= REVIEW_DEPTH
    && source.cached.evals.length === source.sans.length + 1
  const [evals, setEvals] = useState<PositionEval[]>(usable ? source.cached!.evals : [])
  const total = source.sans.length + 1

  useEffect(() => {
    if (usable) return
    let stopped = false
    const run = async () => {
      const chess = new Chess(source.startFen)
      const fens = [chess.fen()]
      for (const san of source.sans) { chess.move(san); fens.push(chess.fen()) }
      const found: PositionEval[] = []
      for (const fen of fens) {
        const board = new Chess(fen)
        const evaluation = board.isGameOver()
          ? terminalEval(fen, board.isCheckmate())
          : await stockfish().evaluate(fen, REVIEW_DEPTH)
        if (stopped || !evaluation) return
        found.push(toPositionEval(evaluation))
        setEvals([...found])
      }
      if (source.id) api.saveReview(source.id, { depth: REVIEW_DEPTH, evals: found }).catch(() => {})
    }
    void run()
    return () => { stopped = true; stockfish().clear() }
  }, [source, usable])

  return { evals, done: evals.length === total, progress: evals.length / total }
}

function Analysis({ source }: { source: ReviewSource }) {
  const { evals, done, progress } = useAnalysis(source)
  if (!done) {
    return (
      <Card className="max-w-xl mx-auto text-center py-10 space-y-4">
        <h1 className="text-xl font-bold">Reviewing {source.white} vs {source.black}</h1>
        <p className="text-muted text-sm">
          Stockfish is checking every position at depth {REVIEW_DEPTH}, in your browser (about half a second each).
          {source.id && ' The result is saved with the game, so next time this opens instantly.'}
        </p>
        <div className="h-3 rounded-full bg-panel-2 overflow-hidden">
          <div className="h-full bg-accent transition-all" style={{ width: `${progress * 100}%` }} />
        </div>
        <p className="text-sm tabular-nums text-muted">{evals.length} / {source.sans.length + 1} positions</p>
      </Card>
    )
  }
  return <ReviewBoard source={source} evals={evals} />
}

// ============================================================
// The review itself
// ============================================================

function ReviewBoard({ source, evals }: { source: ReviewSource; evals: PositionEval[] }) {
  const moves = useMemo(() => reviewMoves(source.startFen, source.sans, evals), [source, evals])
  const fens = useMemo(() => {
    const chess = new Chess(source.startFen)
    return [chess.fen(), ...source.sans.map((san) => { chess.move(san); return chess.fen() })]
  }, [source])
  const summary = { w: summarise(moves, 'w'), b: summarise(moves, 'b') }
  const moments = keyMoments(moves)

  const [ply, setPly] = useState(-1)     // -1 = start (shows the summary)
  const [flipped, setFlipped] = useState(source.black === 'You')
  const [estimate, setEstimate] = useState<Estimate | null>(null)
  const [turk, setTurk] = useState<Record<number, { san: string; uci: string; depth: number } | 'busy'>>({})
  const [retry, setRetry] = useState<{ ply: number; verdict?: string; good?: boolean; uci?: string } | null>(null)
  const [resetKey, setResetKey] = useState(0)   // puts the pieces back after a wrong try

  // Elo estimate from the review's own (deeper) evaluations.
  useEffect(() => {
    if (source.sans.length < 2) return
    api.predict({
      time_control: source.timeControl, sans: source.sans,
      evals: evals.slice(1).map((e) => e.cp), clocks: source.clocks,
      result: source.result, termination: source.termination,
    }).then(setEstimate).catch(() => {})
  }, [source, evals])

  const go = (target: number, sound = false) => {
    const next = Math.max(-1, Math.min(source.sans.length - 1, target))
    if (sound && next > ply && next >= 0) play(soundForSan(source.sans[next]))
    setRetry(null)
    setResetKey((k) => k + 1)
    setPly(next)
  }

  const keyHandler = useRef<(e: KeyboardEvent) => void>(() => {})
  keyHandler.current = (event: KeyboardEvent) => {
    const target = event.target as HTMLElement
    if (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA') return
    if (event.key === 'ArrowLeft') go(ply - 1)
    else if (event.key === 'ArrowRight') go(ply + 1, true)
    else if (event.key === 'ArrowUp') go(-1)
    else if (event.key === 'ArrowDown') go(source.sans.length - 1)
    else if (event.key === 'f') setFlipped((f) => !f)
    else return
    event.preventDefault()
  }
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keyHandler.current(e)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const move: ReviewedMove | null = ply >= 0 ? moves[ply] : null
  const retrying = retry !== null && move !== null && retry.ply === ply
  const fen = retrying ? fens[ply] : fens[ply + 1]
  const shownEval = retrying ? evals[ply] : evals[ply + 1]
  const turn = new Chess(fen).turn()

  // Arrows: Stockfish's best move (green) when it differs from the move
  // played, and Turk's suggestion (blue) when asked.
  const shapes: DrawShape[] = []
  if (move && !retrying && move.before.best && move.before.best !== move.uci && move.label !== 'Forced') {
    shapes.push({ orig: move.before.best.slice(0, 2) as Key, dest: move.before.best.slice(2, 4) as Key, brush: 'green' })
  }
  const turkHere = turk[ply]
  if (turkHere && turkHere !== 'busy' && !retrying) {
    shapes.push({ orig: turkHere.uci.slice(0, 2) as Key, dest: turkHere.uci.slice(2, 4) as Key, brush: 'blue' })
  }
  if (retrying && retry.uci) shapes.push({ orig: retry.uci.slice(0, 2) as Key, dest: retry.uci.slice(2, 4) as Key, brush: retry.good ? 'green' : 'red' })

  const askTurk = () => {
    if (!move) return
    const at = ply
    setTurk((t) => ({ ...t, [at]: 'busy' }))
    api.turkThink(fens[at], 1.0)
      .then((answer) => setTurk((t) => ({ ...t, [at]: { san: answer.move, uci: answer.uci, depth: answer.depth } })))
      .catch(() => setTurk((t) => { const copy = { ...t }; delete copy[at]; return copy }))
  }

  // "Retry": the mover tries again from the position before the mistake.
  const onRetryMove = async (from: Key, to: Key) => {
    if (!move) return
    const chess = new Chess(fens[ply])
    let tried
    try { tried = chess.move({ from, to, promotion: 'q' }) } catch { return }
    play(soundForSan(tried.san))
    setRetry({ ply, verdict: 'Checking…', uci: tried.lan })
    const result = chess.isGameOver() ? terminalEval(chess.fen(), chess.isCheckmate()) : await stockfish().evaluate(chess.fen(), 14)
    if (!result) return
    const sign = move.color === 'w' ? 1 : -1
    const drop = Math.max(0, winPercent(sign * move.before.cp) - winPercent(sign * result.cp))
    const good = drop < 5 || tried.lan === move.before.best
    if (!good) setResetKey((k) => k + 1)
    setRetry({
      ply, uci: tried.lan, good,
      verdict: good ? `${tried.san} works: it keeps your chances (${evalText(result)}).`
        : `${tried.san} still loses ${drop.toFixed(0)}% winning chances (${evalText(result)}). Try again?`,
    })
  }

  const name = (c: 'w' | 'b') => (c === 'w' ? source.white : source.black)
  const marks = moves.map((m) => (['Best', 'Excellent', 'Good'].includes(m.label) ? null
    : { symbol: labelInfo(m.label).symbol, color: labelInfo(m.label).color, title: m.label }))
  const top: 'w' | 'b' = flipped ? 'w' : 'b'
  const bottom: 'w' | 'b' = flipped ? 'b' : 'w'

  const playerRow = (c: 'w' | 'b') => (
    <div className="player-row">
      <div className="flex items-center gap-2 min-w-0">
        <span className={`color-dot ${c}`} />
        <span className="font-semibold truncate">{name(c)}</span>
      </div>
      <div className="text-sm text-muted tabular-nums">
        <span className="text-ink font-semibold">{summary[c].accuracy.toFixed(1)}%</span> accuracy
        {estimate && <> · est. <span className="text-ink font-semibold">{c === 'w' ? estimate.white : estimate.black}</span></>}
      </div>
    </div>
  )

  return (
    <div className="play-layout">
      <div className="board-column">
        {playerRow(top)}
        <div className="board-with-bar">
          <EvalBar evaluation={{ cp: shownEval.cp, mate: shownEval.mate, best: null, depth: 0 }} flipped={flipped} />
          <div className="flex-1">
            <Board
              fen={fen}
              orientation={colorName(bottom)}
              turnColor={colorName(turn)}
              movableColor={retrying ? colorName(move!.color) : undefined}
              dests={retrying ? legalDests(new Chess(fen)) : undefined}
              lastMove={move && !retrying ? [move.uci.slice(0, 2), move.uci.slice(2, 4)] as Key[] : undefined}
              check={new Chess(fen).inCheck()}
              viewOnly={!retrying}
              autoShapes={shapes}
              onMove={onRetryMove}
              resetKey={resetKey}
            />
          </div>
        </div>
        {playerRow(bottom)}
      </div>

      <aside className="side-column">
        <Card className="space-y-1">
          <div className="flex items-center justify-between">
            <h1 className="text-xl font-bold">Game review</h1>
            {source.id && <Link to={`/games/${source.id}`} className="text-sm text-muted hover:text-ink">Back to game</Link>}
          </div>
          <p className="text-sm text-muted">
            {source.white} vs {source.black} · {tcLabel(source.timeControl)} · {source.result ?? 'unfinished'} · Stockfish depth {REVIEW_DEPTH}
          </p>
        </Card>

        {move ? (
          <MoveCard
            move={move} turk={turkHere} onAskTurk={askTurk}
            retry={retrying ? retry : null}
            onRetry={() => setRetry({ ply })}
            onStopRetry={() => setRetry(null)}
          />
        ) : (
          <SummaryCard summary={summary} name={name} estimate={estimate} />
        )}

        <Card className="p-0 overflow-hidden">
          <div className="px-2 pt-2">
            <EvalChart evals={evals.slice(1).map((e) => e.cp)} current={ply} onSelect={(p) => go(p)} height={100} />
          </div>
          <MoveList sans={source.sans} current={ply} onSelect={(p) => go(p, true)} marks={marks} />
          <div className="move-controls">
            <Button variant="ghost" title="Start (↑)" onClick={() => go(-1)}>⏮</Button>
            <Button variant="ghost" title="Back (←)" onClick={() => go(ply - 1)}>◀</Button>
            <Button variant="ghost" title="Forward (→)" onClick={() => go(ply + 1, true)}>▶</Button>
            <Button variant="ghost" title="End (↓)" onClick={() => go(source.sans.length - 1)}>⏭</Button>
            <Button variant="ghost" title="Flip board (F)" onClick={() => setFlipped((f) => !f)}>⇅</Button>
          </div>
        </Card>

        {moments.length > 0 && (
          <Card>
            <h3 className="font-semibold mb-2">Key moments</h3>
            <div className="space-y-1">
              {moments.map((m) => (
                <button key={m.ply} type="button" onClick={() => go(m.ply)}
                  className="w-full flex items-center gap-2 text-left text-sm rounded-md px-2 py-1.5 hover:bg-panel-2">
                  <span className="font-bold w-6" style={{ color: labelInfo(m.label).color }}>{labelInfo(m.label).symbol}</span>
                  <span className="tabular-nums text-muted w-10">{Math.floor(m.ply / 2) + 1}{m.color === 'w' ? '.' : '…'}</span>
                  <span className="font-semibold">{m.san}</span>
                  <span className="text-muted truncate">{name(m.color)}, −{m.winDrop.toFixed(0)}% winning chances</span>
                </button>
              ))}
            </div>
          </Card>
        )}
      </aside>
    </div>
  )
}

function SummaryCard({ summary, name, estimate }: {
  summary: Record<'w' | 'b', ReturnType<typeof summarise>>; name: (c: 'w' | 'b') => string; estimate: Estimate | null
}) {
  return (
    <Card>
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-y-1 text-sm">
        <div className="text-center font-semibold truncate">{name('w')}</div><div />
        <div className="text-center font-semibold truncate">{name('b')}</div>
        <div className="text-center text-3xl font-extrabold tabular-nums">{summary.w.accuracy.toFixed(1)}</div>
        <div className="text-center text-xs text-muted px-3">Accuracy</div>
        <div className="text-center text-3xl font-extrabold tabular-nums">{summary.b.accuracy.toFixed(1)}</div>
        {estimate && (
          <>
            <div className="text-center text-lg font-bold tabular-nums">{estimate.white}</div>
            <div className="text-center text-xs text-muted px-3">Est. Elo</div>
            <div className="text-center text-lg font-bold tabular-nums">{estimate.black}</div>
          </>
        )}
        <div className="text-center tabular-nums text-muted">{summary.w.acpl.toFixed(0)}</div>
        <div className="text-center text-xs text-muted px-3">ACPL</div>
        <div className="text-center tabular-nums text-muted">{summary.b.acpl.toFixed(0)}</div>
        <div className="col-span-3 border-t border-line my-2" />
        {LABELS.map((l) => (
          <div key={l.label} className="contents">
            <div className="text-center tabular-nums font-semibold" style={{ color: summary.w.counts[l.label] ? l.color : 'var(--muted)' }}>{summary.w.counts[l.label]}</div>
            <div className="flex items-center justify-center gap-1.5 text-xs px-3 py-0.5">
              <span className="label-badge" style={{ background: l.color }}>{l.symbol}</span>
              <span className="w-16">{l.label}</span>
            </div>
            <div className="text-center tabular-nums font-semibold" style={{ color: summary.b.counts[l.label] ? l.color : 'var(--muted)' }}>{summary.b.counts[l.label]}</div>
          </div>
        ))}
      </div>
      <p className="text-xs text-muted mt-3">Press → or click a move to step through. Labels come from the drop in the mover's winning chances.</p>
    </Card>
  )
}

const VERDICT: Record<ReviewedMove['label'], string> = {
  Forced: 'is forced', Best: 'is the best move', Excellent: 'is excellent', Good: 'is good',
  Inaccuracy: 'is an inaccuracy', Mistake: 'is a mistake', Blunder: 'is a blunder',
}

function MoveCard({ move, turk, onAskTurk, retry, onRetry, onStopRetry }: {
  move: ReviewedMove
  turk: { san: string; uci: string; depth: number } | 'busy' | undefined
  onAskTurk: () => void
  retry: { verdict?: string; good?: boolean } | null
  onRetry: () => void
  onStopRetry: () => void
}) {
  const info = labelInfo(move.label)
  const canRetry = ['Inaccuracy', 'Mistake', 'Blunder'].includes(move.label)
  const number = `${Math.floor(move.ply / 2) + 1}${move.color === 'w' ? '.' : '…'}`
  return (
    <Card className="space-y-3">
      <div className="flex items-center gap-3">
        <span className="label-badge large" style={{ background: info.color }}>{info.symbol}</span>
        <div>
          <div className="font-bold text-lg">{number} {move.san} <span style={{ color: info.color }}>{VERDICT[move.label]}</span></div>
          <div className="text-xs text-muted tabular-nums">
            Eval {evalText(move.before)} → {evalText(move.after)} · −{move.winDrop.toFixed(1)}% winning chances · accuracy {move.accuracy.toFixed(0)}%
          </div>
        </div>
      </div>
      {retry ? (
        <div className="rounded-lg bg-panel-2 p-3 text-sm">
          <p>{retry.verdict ?? 'Find a better move on the board.'}</p>
          <div className="flex gap-2 mt-2">
            <Button onClick={onStopRetry}>{retry.good ? 'Done' : 'Give up'}</Button>
          </div>
        </div>
      ) : (
        <p className="text-sm">{move.explanation}</p>
      )}
      <div className="flex flex-wrap gap-2">
        {canRetry && !retry && <Button variant="primary" onClick={onRetry}>Retry this move</Button>}
        <Button onClick={onAskTurk} disabled={turk === 'busy'}>
          {turk === 'busy' ? 'Turk is thinking…' : turk ? `Turk would play ${turk.san}` : 'What would Turk play?'}
        </Button>
      </div>
      {turk && turk !== 'busy' && (
        <p className="text-xs text-muted">
          Turk searched {turk.depth} half-moves deep in 1 s (blue arrow){turk.uci === move.before.best ? ', and agrees with Stockfish' : ''}.
          {move.bestSan && <> Stockfish's choice: {move.bestSan} (green arrow).</>}
        </p>
      )}
    </Card>
  )
}
