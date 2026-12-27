import { Chess } from 'chess.js'
import type { Key } from 'chessground/types'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Board, type BoardHandle } from '../components/Board'
import { EloChart } from '../components/EloChart'
import { EvalBar } from '../components/EvalBar'
import { MoveList } from '../components/MoveList'
import { Reasons } from '../components/Reasons'
import { Button, Card, Toggle, copyText, downloadText } from '../components/ui'
import { api, type Estimate, type Result, type Termination, type TurkMove } from '../lib/api'
import { boardOutcome, canMate, colorName, isPromotion, legalDests, soundFor } from '../lib/chess'
import { useSetting } from '../lib/settings'
import { play, preloadSounds, setSoundEnabled } from '../lib/sounds'
import { stockfish, terminalEval, type Evaluation } from '../lib/stockfish'
import { PRESETS, TRAINED, formatClock, label as tcLabel, parse as parseTc, speed } from '../lib/timeControls'

// ============================================================
// Setup
// ============================================================

type Mode = 'turk' | 'local'

interface Setup {
  mode: Mode
  timeControl: string            // "180+2"
  humanColor: 'w' | 'b'          // vs Turk only
  level: number                  // vs Turk only
}

export const LEVELS = [
  { level: 1, name: 'Fast', seconds: 0.1, blurb: 'Thinks ~0.1s a move' },
  { level: 2, name: 'Casual', seconds: 0.5, blurb: 'Thinks ~0.5s a move' },
  { level: 3, name: 'Club', seconds: 1.5, blurb: 'Thinks ~1.5s a move' },
  { level: 4, name: 'Serious', seconds: 3, blurb: 'Thinks up to 3s a move' },
]

function SetupScreen({ mode, onStart }: { mode: Mode; onStart: (s: Setup) => void }) {
  const [timeControl, setTimeControl] = useSetting('setup.tc', '180+2')
  const [color, setColor] = useSetting<'w' | 'b' | 'random'>('setup.color', 'w')
  const [level, setLevel] = useSetting('setup.level', 3)
  const [customMinutes, setCustomMinutes] = useState(15)
  const [customIncrement, setCustomIncrement] = useState(10)
  const custom = !PRESETS.includes(timeControl)

  const start = () => onStart({
    mode,
    timeControl,
    level,
    humanColor: color === 'random' ? (Math.random() < 0.5 ? 'w' : 'b') : color,
  })

  return (
    <div className="mx-auto max-w-xl">
      <h1 className="page-title">{mode === 'turk' ? 'Play vs Turk' : 'Play a friend'}</h1>
      <p className="text-muted mb-6">
        {mode === 'turk'
          ? 'Turk is our own engine, written from scratch in Python. Stockfish only judges the moves, so the Elo model can rate you both.'
          : 'Two players, one screen. The Elo model estimates both of your ratings live, move by move.'}
      </p>
      <Card className="space-y-6">
        <section>
          <h2 className="section-label">Time control</h2>
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
            {PRESETS.map((tc) => (
              <button key={tc} type="button" onClick={() => setTimeControl(tc)}
                className={`choice ${tc === timeControl ? 'selected' : ''}`}>
                <span className="text-lg font-semibold tabular-nums">{tcLabel(tc)}</span>
                <span className="text-xs text-muted">{speed(tc)}</span>
              </button>
            ))}
            <button type="button" onClick={() => setTimeControl(`${customMinutes * 60}+${customIncrement}`)}
              className={`choice ${custom ? 'selected' : ''}`}>
              <span className="text-lg font-semibold">Custom</span>
              <span className="text-xs text-muted">{custom ? tcLabel(timeControl) : 'min | sec'}</span>
            </button>
          </div>
          {custom && (
            <div className="mt-3 flex flex-wrap items-center gap-3 text-sm">
              <label className="flex items-center gap-2">Minutes
                <input type="number" min={0.5} max={180} step={0.5} value={customMinutes} className="input w-20"
                  onChange={(e) => { const m = Number(e.target.value); setCustomMinutes(m); setTimeControl(`${Math.round(m * 60)}+${customIncrement}`) }} />
              </label>
              <label className="flex items-center gap-2">Increment (s)
                <input type="number" min={0} max={60} value={customIncrement} className="input w-20"
                  onChange={(e) => { const i = Number(e.target.value); setCustomIncrement(i); setTimeControl(`${Math.round(customMinutes * 60)}+${i}`) }} />
              </label>
              <p className="text-muted text-xs w-full">
                The Elo model was trained on 1|0, 3|0, 3|2, 5|0 and 10|0; other time controls are rated with the closest speed's model.
              </p>
            </div>
          )}
        </section>

        {mode === 'turk' && (
          <>
            <section>
              <h2 className="section-label">You play</h2>
              <div className="grid grid-cols-3 gap-2">
                {([['w', 'White'], ['random', 'Random'], ['b', 'Black']] as const).map(([value, name]) => (
                  <button key={value} type="button" onClick={() => setColor(value)}
                    className={`choice ${color === value ? 'selected' : ''}`}>
                    <span className={`color-dot ${value}`} />
                    <span>{name}</span>
                  </button>
                ))}
              </div>
            </section>
            <section>
              <h2 className="section-label">Turk's level</h2>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {LEVELS.map((l) => (
                  <button key={l.level} type="button" onClick={() => setLevel(l.level)}
                    className={`choice ${level === l.level ? 'selected' : ''}`}>
                    <span className="font-semibold">{l.level}. {l.name}</span>
                    <span className="text-xs text-muted">{l.blurb}</span>
                  </button>
                ))}
              </div>
              <p className="text-xs text-muted mt-2">
                Levels are thinking time, not a promised rating. With little time on its clock, Turk thinks less.
              </p>
            </section>
          </>
        )}

        <Button variant="primary" className="w-full py-3 text-base" onClick={start}>Start game</Button>
      </Card>
    </div>
  )
}

// ============================================================
// The game
// ============================================================

export interface Over {
  result: Result
  termination: Termination
  reason: string
}

export interface Clocks {
  white: number            // ms left when the clock last switched
  black: number
  since: number | null     // performance.now() when the running clock started
}

export function remaining(clocks: Clocks, side: 'w' | 'b', turn: 'w' | 'b', now = performance.now()) {
  const base = side === 'w' ? clocks.white : clocks.black
  return clocks.since !== null && side === turn ? base - (now - clocks.since) : base
}

export function Clock({ clocks, side, turn, active }: { clocks: Clocks; side: 'w' | 'b'; turn: 'w' | 'b'; active: boolean }) {
  const [, redraw] = useState(0)
  useEffect(() => {
    if (!active) return
    const timer = setInterval(() => redraw((n) => n + 1), 100)
    return () => clearInterval(timer)
  }, [active])
  const ms = remaining(clocks, side, turn)
  return (
    <div className={`clock ${active ? 'running' : ''} ${ms < 20000 ? 'low' : ''}`}>
      {formatClock(ms)}
    </div>
  )
}

function Game({ setup, onNewGame, onRematch }: { setup: Setup; onNewGame: () => void; onRematch: () => void }) {
  const { mode, timeControl, humanColor, level } = setup
  const { base, increment } = parseTc(timeControl)
  const vsTurk = mode === 'turk'
  const turkColor = humanColor === 'w' ? 'b' : 'w'

  const chess = useRef(new Chess())
  const gameId = useRef(`${Date.now()}`)
  const board = useRef<BoardHandle>(null)

  // Everything the board and panel show. Moves only change this on a
  // move; the clocks redraw themselves (see <Clock>).
  const [fen, setFen] = useState(chess.current.fen())
  const [sans, setSans] = useState<string[]>([])
  const [ucis, setUcis] = useState<string[]>([])
  const [fens, setFens] = useState<string[]>([chess.current.fen()])
  const [clockLog, setClockLog] = useState<number[]>([])       // seconds left after each move
  const [evals, setEvals] = useState<(Evaluation | null)[]>([])
  const [clocks, setClocks] = useState<Clocks>({ white: base * 1000, black: base * 1000, since: null })
  const [over, setOver] = useState<Over | null>(null)
  const [estimate, setEstimate] = useState<Estimate | null>(null)
  const [estimateIsFinal, setEstimateIsFinal] = useState(false)  // includes the result
  const [history, setHistory] = useState<[number, number, number][]>([])
  const [turkThinking, setTurkThinking] = useState(false)
  const [turkLast, setTurkLast] = useState<TurkMove | null>(null)
  const [promotion, setPromotion] = useState<{ from: string; to: string } | null>(null)
  const [viewPly, setViewPly] = useState<number | null>(null)  // null = live position
  const [saved, setSaved] = useState<{ id: string; pgn: string } | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [flipped, setFlipped] = useState(vsTurk && humanColor === 'b')
  const [showModal, setShowModal] = useState(true)
  const [copied, setCopied] = useState(false)

  const [showElo, setShowElo] = useSetting('show.elo', true)
  const [showEval, setShowEval] = useSetting('show.eval', true)
  const [sound, setSound] = useSetting('sound', true)
  useEffect(() => setSoundEnabled(sound), [sound])

  // Refs mirror the state that timers and async callbacks need.
  const live = useRef({ clocks, over, sans })
  live.current = { clocks, over, sans }
  const premoving = useRef(false)
  const lowTimeWarned = useRef({ w: false, b: false })

  const turn = chess.current.turn()
  const started = sans.length >= 2      // like lichess: clocks start after both first moves

  useEffect(() => { preloadSounds(); play('start') }, [])

  // ---------------- ending the game ----------------

  const finish = useCallback((o: Over) => {
    if (live.current.over) return
    const now = performance.now()
    setClocks((c) => {
      if (c.since === null) return c
      const side = chess.current.turn()
      const left = remaining(c, side, side, now)
      return side === 'w' ? { ...c, white: left, since: null } : { ...c, black: left, since: null }
    })
    setOver(o)
    setTurkThinking(false)
    board.current?.cancelPremove()
    play('end')
  }, [])

  // Flag fall and the low-time warning, checked 10x a second.
  useEffect(() => {
    if (over || !started) return
    const timer = setInterval(() => {
      const side = chess.current.turn()
      const left = remaining(live.current.clocks, side, side)
      const warnAt = Math.min(20000, base * 100)  // 10% of the base time, at most 20s
      const human = !vsTurk || side === humanColor
      if (human && left < warnAt && !lowTimeWarned.current[side]) {
        lowTimeWarned.current[side] = true
        play('lowTime')
      }
      if (left <= 0) {
        const winner = side === 'w' ? 'b' : 'w'
        finish(canMate(chess.current, winner)
          ? { result: winner === 'w' ? '1-0' : '0-1', termination: 'Time forfeit', reason: 'on time' }
          : { result: '1/2-1/2', termination: 'Time forfeit', reason: 'timeout vs insufficient material' })
      }
    }, 100)
    return () => clearInterval(timer)
  }, [over, started, base, vsTurk, humanColor, finish])

  // ---------------- making a move ----------------

  const applyMove = useCallback((move: { from: string; to: string; promotion?: string }) => {
    if (live.current.over) return false
    const game = chess.current
    const mover = game.turn()
    let played
    try {
      played = game.move(move)
    } catch {
      play('illegal')
      setFen(game.fen())    // put the dragged piece back
      return false
    }
    const now = performance.now()
    const plyIndex = live.current.sans.length

    // Clocks: charge the mover for this move, add the increment, start the
    // opponent. As on lichess, the first move of each side is free (no
    // clock running, no increment), so saved clocks match the training data.
    const c = live.current.clocks
    let left = mover === 'w' ? c.white : c.black
    if (c.since !== null) left -= now - c.since - increment * 1000
    const next: Clocks = mover === 'w' ? { ...c, white: left } : { ...c, black: left }
    next.since = plyIndex + 1 >= 2 ? now : null
    setClocks(next)

    setSans((s) => [...s, played.san])
    setUcis((u) => [...u, played.lan])
    setFens((f) => [...f, game.fen()])
    setClockLog((l) => [...l, left / 1000])
    setEvals((e) => [...e, null])
    setFen(game.fen())
    setViewPly(null)
    play(soundFor(played, game))

    // Stockfish judges every move (in the background).
    const id = gameId.current
    const position = game.fen()
    const outcome = boardOutcome(game)
    const judged = outcome
      ? Promise.resolve(terminalEval(position, game.isCheckmate()))
      : stockfish().evaluate(position)
    judged.then((evaluation) => {
      if (!evaluation || id !== gameId.current) return
      setEvals((e) => e.map((v, i) => (i === plyIndex ? evaluation : v)))
    })

    if (outcome) finish({ ...outcome, termination: 'Normal' })
    return true
  }, [increment, finish])

  // The human moved a piece on the board.
  const onBoardMove = useCallback((from: Key, to: Key) => {
    if (isPromotion(chess.current, from, to)) {
      if (premoving.current) {
        applyMove({ from, to, promotion: 'q' })  // premoves promote to a queen
      } else {
        setPromotion({ from, to })
      }
      return
    }
    applyMove({ from, to })
  }, [applyMove])

  // ---------------- Turk's moves ----------------

  useEffect(() => {
    if (!vsTurk || over || turn !== turkColor || turkThinking) return
    const id = gameId.current
    const ply = sans.length
    setTurkThinking(true)
    api.turkMove({
      game_id: id,
      moves: ucis,
      level,
      clock_seconds: remaining(clocks, turkColor, turn) / 1000,
      increment,
    }).then((answer) => {
      if (id !== gameId.current || live.current.over || live.current.sans.length !== ply) return
      setTurkLast(answer)
      const move = { from: answer.move.slice(0, 2), to: answer.move.slice(2, 4), promotion: answer.move[4] }
      applyMove(move)
    }).catch((e: Error) => setError(`Turk could not move: ${e.message}. Is the Python server running?`))
      .finally(() => setTurkThinking(false))
    // Run once per position where it's Turk's turn.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vsTurk, over, turn, sans.length])

  // After Turk moves, play the human's premove (if one is queued).
  useEffect(() => {
    if (!vsTurk || over || turn !== humanColor) return
    const timer = setTimeout(() => {
      premoving.current = true
      board.current?.playPremove()
      premoving.current = false
    }, 0)
    return () => clearTimeout(timer)
  }, [fen, vsTurk, over, turn, humanColor])

  // ---------------- the Elo estimate ----------------

  // How many moves Stockfish has judged, counting from the start.
  const analysed = useMemo(() => {
    const first = evals.findIndex((e) => e === null)
    return first === -1 ? evals.length : first
  }, [evals])
  const allAnalysed = analysed === sans.length
  const request = useRef(0)

  useEffect(() => {
    if (analysed < 2) return
    const final = over !== null && allAnalysed
    const number = ++request.current
    api.predict({
      time_control: timeControl,
      sans: sans.slice(0, analysed),
      evals: evals.slice(0, analysed).map((e) => e!.cp),
      clocks: clockLog.slice(0, analysed),
      result: final ? over!.result : null,
      termination: final ? over!.termination : null,
    }).then((answer) => {
      if (number !== request.current) return  // a newer request is on its way
      setEstimate(answer)
      setEstimateIsFinal(final)
      setHistory((h) => (h.length && h[h.length - 1][0] === analysed
        ? [...h.slice(0, -1), [analysed, answer.white, answer.black]]
        : [...h, [analysed, answer.white, answer.black]]))
    }).catch((e: Error) => setError(`Elo model unavailable: ${e.message}`))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysed, over, allAnalysed])

  // ---------------- saving the finished game ----------------

  const finalReady = over !== null && allAnalysed && (sans.length < 2 || estimateIsFinal)
  const saving = useRef(false)
  useEffect(() => {
    if (!finalReady || saving.current || sans.length === 0) return
    saving.current = true
    const names = vsTurk
      ? { you: 'You', turk: `Turk (level ${level})` }
      : { you: 'White', turk: 'Black' }
    api.saveGame({
      mode,
      white: vsTurk ? (humanColor === 'w' ? names.you : names.turk) : 'White',
      black: vsTurk ? (humanColor === 'b' ? names.you : names.turk) : 'Black',
      time_control: timeControl,
      result: over!.result,
      termination: over!.termination,
      reason: over!.reason,
      sans,
      ucis,
      evals: evals.map((e) => e?.cp ?? null),
      clocks: clockLog.map((c) => Math.round(c)),   // whole seconds, like lichess
      history,
      estimate: sans.length >= 2 ? estimate : null,
      turk_level: vsTurk ? level : null,
    }).then(setSaved).catch((e: Error) => setSaveError(e.message))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [finalReady])

  // ---------------- keyboard: step through the moves ----------------

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.target as HTMLElement).tagName === 'INPUT') return
      const last = sans.length - 1
      const at = viewPly ?? last
      if (event.key === 'ArrowLeft') setViewPly(Math.max(-1, at - 1))
      else if (event.key === 'ArrowRight') setViewPly(at + 1 >= last ? null : at + 1)
      else if (event.key === 'ArrowUp') setViewPly(-1)
      else if (event.key === 'ArrowDown') setViewPly(null)
      else if (event.key === 'f') setFlipped((f) => !f)
      else return
      event.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [sans.length, viewPly])

  // ---------------- what to draw ----------------

  const viewing = viewPly !== null && viewPly < sans.length - 1
  const shownPly = viewing ? viewPly! : sans.length - 1
  const shownFen = viewing ? fens[viewPly! + 1] : fen
  const dests = useMemo(() => legalDests(chess.current), [fen])  // eslint-disable-line react-hooks/exhaustive-deps
  const lastUci = shownPly >= 0 ? ucis[shownPly] : undefined
  const lastMove = lastUci ? [lastUci.slice(0, 2), lastUci.slice(2, 4)] as Key[] : undefined
  const latestEval = (() => {
    for (let i = Math.min(shownPly, evals.length - 1); i >= 0; i--) if (evals[i]) return evals[i]
    return null
  })()
  const shownInCheck = viewing ? new Chess(shownFen).inCheck() : chess.current.inCheck()

  const movable = over || viewing ? undefined : vsTurk ? colorName(humanColor) : 'both'
  const bottom: 'w' | 'b' = flipped ? 'b' : 'w'
  const top: 'w' | 'b' = flipped ? 'w' : 'b'
  const name = (side: 'w' | 'b') => vsTurk
    ? (side === humanColor ? 'You' : `Turk · level ${level}`)
    : (side === 'w' ? 'White' : 'Black')

  const resign = () => {
    if (over || sans.length === 0) return
    const loser = vsTurk ? humanColor : turn
    finish({ result: loser === 'w' ? '0-1' : '1-0', termination: 'Normal', reason: 'resignation' })
  }
  const agreeDraw = () => {
    if (over || sans.length < 2) return
    finish({ result: '1/2-1/2', termination: 'Normal', reason: 'agreement' })
  }

  const player = (side: 'w' | 'b') => {
    const stats = estimate ? (side === 'w' ? estimate.white_stats : estimate.black_stats) : null
    const elo = estimate ? (side === 'w' ? estimate.white : estimate.black) : null
    const revealed = showElo || over !== null
    return (
      <div className="player-row">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className={`color-dot ${side}`} />
            <span className="font-semibold truncate">{name(side)}</span>
            {vsTurk && side === turkColor && turkThinking && <span className="thinking">thinking</span>}
          </div>
          <div className="text-sm text-muted tabular-nums mt-0.5">
            {!revealed ? 'Elo hidden'
              : elo === null ? 'Elo after the first moves'
                : <>Est. <span className="text-ink font-semibold">{elo}</span>
                  {stats?.accuracy != null && <> · {Math.round(stats.accuracy)}% acc</>}
                  {stats?.acpl != null && <> · ACPL {Math.round(stats.acpl)}</>}
                </>}
          </div>
        </div>
        <Clock clocks={clocks} side={side} turn={turn} active={started && !over && turn === side} />
      </div>
    )
  }

  const status = over
    ? `${over.result === '1/2-1/2' ? 'Draw' : over.result === '1-0' ? 'White wins' : 'Black wins'} · ${over.reason}`
    : estimate && !estimate.reliable ? `Early estimate (${estimate.plies}/20 half-moves)`
      : analysed < sans.length ? `Stockfish is judging move ${Math.ceil((analysed + 1) / 2)}…`
        : 'Estimating live'

  return (
    <div className="play-layout">
      <div className="board-column">
        {player(top)}
        <div className="board-with-bar">
          {showEval && <EvalBar evaluation={latestEval} flipped={flipped} thinking={analysed < sans.length && !viewing} />}
          <div className="relative flex-1">
            <Board
              ref={board}
              fen={shownFen}
              orientation={colorName(bottom)}
              turnColor={colorName(turn)}
              movableColor={movable}
              dests={dests}
              lastMove={lastMove}
              check={shownInCheck}
              premoves={vsTurk && !over && !viewing}
              onMove={onBoardMove}
              onPremoveSet={() => play('premove')}
            />
            {promotion && (
              <div className="promotion" onClick={() => {
                // Cancelled: a changed string makes the board redraw the real position.
                setPromotion(null); setFen(chess.current.fen() + ' ')
              }}>
                <div className="promotion-box" onClick={(e) => e.stopPropagation()}>
                  {(['q', 'r', 'b', 'n'] as const).map((piece) => (
                    <button key={piece} type="button" className="promotion-piece"
                      onClick={() => { const p = promotion; setPromotion(null); applyMove({ ...p, promotion: piece }) }}>
                      <img src={`/pieces/${turn}${piece.toUpperCase()}.png`} alt={piece} />
                    </button>
                  ))}
                </div>
              </div>
            )}
            {over && showModal && (
              <ResultModal
                over={over} estimate={finalReady ? estimate : null} saved={saved} saveError={saveError}
                vsTurk={vsTurk} humanColor={humanColor} copied={copied}
                onCopy={async () => { if (saved) { setCopied(await copyText(saved.pgn)); setTimeout(() => setCopied(false), 1500) } }}
                onDownload={() => saved && downloadText(`game-${saved.id}.pgn`, saved.pgn)}
                onClose={() => setShowModal(false)} onRematch={onRematch} onNewGame={onNewGame}
              />
            )}
          </div>
        </div>
        {player(bottom)}
      </div>

      <aside className="side-column">
        <Card className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-sm font-semibold">
                {vsTurk ? `vs Turk · level ${level}` : 'Local game'} · {tcLabel(timeControl)}
              </div>
              <div className="text-xs text-muted">
                {speed(timeControl)}{!TRAINED.has(timeControl) && ' · rated with the closest model'}
              </div>
            </div>
            <span className={`status ${over ? 'done' : ''}`}>{status}</span>
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-2">
            <Toggle label="Elo estimate" on={showElo} onChange={setShowElo} />
            <Toggle label="Eval bar" on={showEval} onChange={setShowEval} />
            <Toggle label="Sound" on={sound} onChange={setSound} />
          </div>
        </Card>

        <Card className="p-0 overflow-hidden">
          <MoveList sans={sans} current={shownPly} onSelect={(ply) => setViewPly(ply >= sans.length - 1 ? null : ply)} />
          <div className="move-controls">
            <Button variant="ghost" title="Start (↑)" onClick={() => setViewPly(-1)}>⏮</Button>
            <Button variant="ghost" title="Back (←)" onClick={() => setViewPly(Math.max(-1, shownPly - 1))}>◀</Button>
            <Button variant="ghost" title="Forward (→)" onClick={() => setViewPly(shownPly + 1 >= sans.length - 1 ? null : shownPly + 1)}>▶</Button>
            <Button variant="ghost" title="Live position (↓)" onClick={() => setViewPly(null)}>⏭</Button>
            <Button variant="ghost" title="Flip board (F)" onClick={() => setFlipped((f) => !f)}>⇅</Button>
          </div>
          <div className="flex gap-2 p-3 border-t border-line">
            {!over ? (
              <>
                <Button onClick={resign} disabled={sans.length === 0} className="flex-1">Resign</Button>
                {!vsTurk && <Button onClick={agreeDraw} disabled={sans.length < 2} className="flex-1">Agree draw</Button>}
              </>
            ) : (
              <>
                <Button variant="primary" onClick={onRematch} className="flex-1">Rematch</Button>
                <Button onClick={onNewGame} className="flex-1">New game</Button>
                {!showModal && <Button onClick={() => setShowModal(true)}>Result</Button>}
              </>
            )}
          </div>
        </Card>

        {(showElo || over) && (
          <Card className="space-y-3">
            <div className="flex items-baseline justify-between">
              <h3 className="font-semibold">Elo estimate</h3>
              <span className="text-xs text-muted">{estimate ? `${estimate.speed} model` : ''}</span>
            </div>
            {history.length >= 2 ? <EloChart history={history} height={140} />
              : <p className="text-sm text-muted">The graph appears once both players have moved and Stockfish has judged the moves.</p>}
            {estimate?.white_reasons && (
              <details className="group">
                <summary className="cursor-pointer text-sm text-muted hover:text-ink">Why these numbers?</summary>
                <div className="grid gap-4 mt-3 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
                  <div>
                    <div className="text-sm font-semibold mb-1">{name('w')}: {estimate.white}</div>
                    <Reasons reasons={estimate.white_reasons} average={estimate.average} />
                  </div>
                  <div>
                    <div className="text-sm font-semibold mb-1">{name('b')}: {estimate.black}</div>
                    <Reasons reasons={estimate.black_reasons!} average={estimate.average} />
                  </div>
                </div>
              </details>
            )}
          </Card>
        )}

        {vsTurk && turkLast && (
          <Card className="text-sm">
            <h3 className="font-semibold mb-2">Turk's last move: {turkLast.san}</h3>
            <dl className="stat-grid">
              <dt>Searched</dt><dd>{turkLast.depth} plies deep</dd>
              <dt>Positions</dt><dd>{turkLast.nodes.toLocaleString()}</dd>
              <dt>Time</dt><dd>{turkLast.seconds.toFixed(2)}s of {turkLast.budget.toFixed(2)}s</dd>
              <dt>Its eval</dt><dd>{(turkLast.score / 100).toFixed(2)}</dd>
            </dl>
          </Card>
        )}

        {error && <Card className="text-sm text-bad">{error}</Card>}
      </aside>
    </div>
  )
}

function ResultModal(props: {
  over: Over; estimate: Estimate | null; saved: { id: string; pgn: string } | null; saveError: string | null
  vsTurk: boolean; humanColor: 'w' | 'b'; copied: boolean
  onCopy: () => void; onDownload: () => void; onClose: () => void; onRematch: () => void; onNewGame: () => void
}) {
  const { over, estimate, saved, vsTurk, humanColor } = props
  let title = over.result === '1/2-1/2' ? 'Draw' : over.result === '1-0' ? 'White won' : 'Black won'
  if (vsTurk && over.result !== '1/2-1/2') {
    const humanWon = (over.result === '1-0') === (humanColor === 'w')
    title = humanWon ? 'You won!' : 'Turk won'
  }
  return (
    <div className="modal-backdrop" onClick={props.onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <button type="button" className="modal-close" onClick={props.onClose} aria-label="Close">×</button>
        <h2 className="text-2xl font-bold">{title}</h2>
        <p className="text-muted mb-4">by {over.reason}</p>
        {estimate ? (
          <div className="grid grid-cols-2 gap-3 mb-4">
            {(['w', 'b'] as const).map((side) => (
              <div key={side} className="rounded-lg bg-panel-2 p-3 text-center">
                <div className="text-xs text-muted flex items-center justify-center gap-1.5">
                  <span className={`color-dot ${side}`} />
                  {vsTurk ? (side === humanColor ? 'You' : 'Turk') : side === 'w' ? 'White' : 'Black'}
                </div>
                <div className="text-3xl font-bold tabular-nums">{side === 'w' ? estimate.white : estimate.black}</div>
                <div className="text-xs text-muted">estimated Elo</div>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-sm text-muted mb-4">Stockfish is finishing the last moves, then the final estimate appears…</p>
        )}
        <div className="grid grid-cols-2 gap-2">
          <Button variant="primary" onClick={props.onRematch}>Rematch</Button>
          <Button onClick={props.onNewGame}>New game</Button>
          <Button onClick={props.onCopy} disabled={!saved}>{props.copied ? 'Copied!' : 'Copy PGN'}</Button>
          <Button onClick={props.onDownload} disabled={!saved}>Download PGN</Button>
        </div>
        {saved && (
          <div className="flex justify-center gap-4 mt-3 text-sm">
            <Link to={`/review/${saved.id}`} className="text-accent font-semibold hover:underline">Game review →</Link>
            <Link to={`/games/${saved.id}`} className="text-muted hover:text-ink hover:underline">My games</Link>
          </div>
        )}
        {props.saveError && <p className="text-sm text-bad mt-2">Could not save the game: {props.saveError}</p>}
      </div>
    </div>
  )
}

// ============================================================
// Page
// ============================================================

export default function Play() {
  const { mode: modeParam } = useParams()
  const mode: Mode = modeParam === 'friend' ? 'local' : 'turk'
  const [setup, setSetup] = useState<Setup | null>(null)
  const [round, setRound] = useState(0)

  useEffect(() => { setSetup(null) }, [mode])

  if (!setup) return <SetupScreen mode={mode} onStart={(s) => { setSetup(s); setRound((r) => r + 1) }} />
  return (
    <Game
      key={round}
      setup={setup}
      onNewGame={() => { stockfish().clear(); setSetup(null) }}
      onRematch={() => {
        stockfish().clear()
        // Rematch vs Turk swaps colours, like chess.com.
        if (setup.mode === 'turk') setSetup({ ...setup, humanColor: setup.humanColor === 'w' ? 'b' : 'w' })
        setRound((r) => r + 1)
      }}
    />
  )
}
