import { Chess } from 'chess.js'
import type { Key } from 'chessground/types'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import {
  CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { Board } from '../components/Board'
import { EloChart } from '../components/EloChart'
import { EvalBar } from '../components/EvalBar'
import { SERIES, axisTick, tooltipStyle } from '../components/Explainer'
import { MoveList } from '../components/MoveList'
import { Button, Card, Toggle } from '../components/ui'
import {
  api, type Estimate, type Ladder, type LadderGame, type StockfishMove, type TurkMove,
} from '../lib/api'
import { boardOutcome, canMate, colorName, soundFor } from '../lib/chess'
import { useSetting } from '../lib/settings'
import { play, preloadSounds, setSoundEnabled } from '../lib/sounds'
import { stockfish, terminalEval, type Evaluation } from '../lib/stockfish'
import { PRESETS, label as tcLabel, parse as parseTc, speed } from '../lib/timeControls'
import { Clock, LEVELS, type Clocks, type Over } from './Play'

// Turk vs Stockfish: watch one game live, or run a match / ladder of
// many games in the background to measure Turk's rating.

type Strength = { kind: 'elo'; value: number } | { kind: 'skill'; value: number } | { kind: 'full' }

const strengthName = (s: Strength) =>
  s.kind === 'elo' ? `Stockfish ${s.value}` : s.kind === 'skill' ? `Stockfish skill ${s.value}` : 'Stockfish (full strength)'

export default function Arena() {
  const [tab, setTab] = useSetting<'watch' | 'ladder'>('arena.tab', 'watch')
  return (
    <div className="space-y-6">
      <div>
        <h1 className="page-title">Turk vs Stockfish</h1>
        <p className="text-muted max-w-3xl">
          Stockfish is the strongest chess engine in the world, and it can be told to play at a set rating.
          That makes it a measuring stick: watch Turk play it, or run a whole ladder of games to see where Turk's rating lands.
          {' '}<Link to="/how-turk#vs-stockfish" className="text-accent">What we found →</Link>
        </p>
      </div>
      <div className="flex gap-2">
        <button type="button" onClick={() => setTab('watch')} className={`choice flex-row! px-4 ${tab === 'watch' ? 'selected' : ''}`}>Watch a game</button>
        <button type="button" onClick={() => setTab('ladder')} className={`choice flex-row! px-4 ${tab === 'ladder' ? 'selected' : ''}`}>Match &amp; ladder</button>
      </div>
      {tab === 'watch' ? <Watch /> : <LadderPanel />}
    </div>
  )
}

// ============================================================
// Watching one game
// ============================================================

interface WatchSetup {
  level: number
  strength: Strength
  timeControl: string
  turkColor: 'w' | 'b'
  fast: boolean
}

function StrengthPicker({ value, onChange }: { value: Strength; onChange: (s: Strength) => void }) {
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        {([['elo', 'Rating (calibrated)'], ['skill', 'Skill level (weaker)'], ['full', 'Full strength']] as const).map(([kind, name]) => (
          <button key={kind} type="button"
            onClick={() => onChange(kind === 'elo' ? { kind, value: 1500 } : kind === 'skill' ? { kind, value: 3 } : { kind })}
            className={`choice flex-row! px-3 py-1.5 text-sm ${value.kind === kind ? 'selected' : ''}`}>{name}</button>
        ))}
      </div>
      {value.kind === 'elo' && (
        <label className="flex items-center gap-3 text-sm">
          <input type="range" min={1320} max={3190} step={10} value={value.value} className="flex-1"
            onChange={(e) => onChange({ kind: 'elo', value: Number(e.target.value) })} />
          <span className="tabular-nums font-semibold w-12 text-right">{value.value}</span>
        </label>
      )}
      {value.kind === 'skill' && (
        <label className="flex items-center gap-3 text-sm">
          <input type="range" min={0} max={20} step={1} value={value.value} className="flex-1"
            onChange={(e) => onChange({ kind: 'skill', value: Number(e.target.value) })} />
          <span className="tabular-nums font-semibold w-12 text-right">{value.value}</span>
        </label>
      )}
      <p className="text-xs text-muted">
        {value.kind === 'elo' && 'Stockfish limits itself to play like a player of this rating (its UCI_Elo setting, calibrated by the Stockfish team; 1320 is its lowest).'}
        {value.kind === 'skill' && 'Stockfish\'s older "Skill Level" knob (0–20): it deliberately picks worse moves. Lower levels go below 1320, but they are not calibrated to a rating.'}
        {value.kind === 'full' && 'No limit: Stockfish 18 at full strength (well over 3000). Turk will lose.'}
      </p>
    </div>
  )
}

function Watch() {
  const [setup, setSetup] = useState<WatchSetup | null>(null)
  const [round, setRound] = useState(0)
  const [level, setLevel] = useSetting('arena.level', 2)
  const [strength, setStrength] = useSetting<Strength>('arena.strength', { kind: 'elo', value: 1500 })
  const [timeControl, setTimeControl] = useSetting('arena.tc', '180+2')
  const [color, setColor] = useSetting<'w' | 'b' | 'random'>('arena.color', 'w')
  const [fast, setFast] = useSetting('arena.fast', false)

  if (setup) {
    return <ArenaGame key={round} setup={setup} onNew={() => setSetup(null)}
      onRematch={() => { setSetup({ ...setup, turkColor: setup.turkColor === 'w' ? 'b' : 'w' }); setRound((r) => r + 1) }} />
  }
  return (
    <Card className="max-w-2xl space-y-6">
      <section>
        <h2 className="section-label">Turk's level</h2>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {LEVELS.map((l) => (
            <button key={l.level} type="button" onClick={() => setLevel(l.level)} className={`choice ${level === l.level ? 'selected' : ''}`}>
              <span className="font-semibold">{l.level}. {l.name}</span><span className="text-xs text-muted">{l.blurb}</span>
            </button>
          ))}
        </div>
      </section>
      <section>
        <h2 className="section-label">Stockfish's strength</h2>
        <StrengthPicker value={strength} onChange={setStrength} />
      </section>
      <section>
        <h2 className="section-label">Time control</h2>
        <div className="grid grid-cols-5 gap-2">
          {PRESETS.map((tc) => (
            <button key={tc} type="button" onClick={() => setTimeControl(tc)} className={`choice ${tc === timeControl ? 'selected' : ''}`}>
              <span className="font-semibold tabular-nums">{tcLabel(tc)}</span><span className="text-xs text-muted">{speed(tc)}</span>
            </button>
          ))}
        </div>
      </section>
      <section className="grid gap-4 sm:grid-cols-2">
        <div>
          <h2 className="section-label">Turk plays</h2>
          <div className="grid grid-cols-3 gap-2">
            {([['w', 'White'], ['random', 'Random'], ['b', 'Black']] as const).map(([value, name]) => (
              <button key={value} type="button" onClick={() => setColor(value)} className={`choice ${color === value ? 'selected' : ''}`}>
                <span className={`color-dot ${value}`} /><span className="text-sm">{name}</span>
              </button>
            ))}
          </div>
        </div>
        <div>
          <h2 className="section-label">Speed</h2>
          <div className="grid grid-cols-2 gap-2">
            <button type="button" onClick={() => setFast(false)} className={`choice ${!fast ? 'selected' : ''}`}><span className="text-sm">Normal</span><span className="text-xs text-muted">pause to watch</span></button>
            <button type="button" onClick={() => setFast(true)} className={`choice ${fast ? 'selected' : ''}`}><span className="text-sm">Fast-forward</span><span className="text-xs text-muted">no pauses</span></button>
          </div>
        </div>
      </section>
      <Button variant="primary" className="w-full py-3 text-base" onClick={() => {
        setSetup({ level, strength, timeControl, fast, turkColor: color === 'random' ? (Math.random() < 0.5 ? 'w' : 'b') : color })
        setRound((r) => r + 1)
      }}>Start the game</Button>
      <p className="text-xs text-muted">Both engines play on a real clock and use the same time rule: about 1/30 of the clock left plus the increment per move (Turk never more than its level allows, Stockfish never more than 3 s).</p>
    </Card>
  )
}

function ArenaGame({ setup, onNew, onRematch }: { setup: WatchSetup; onNew: () => void; onRematch: () => void }) {
  const { level, strength, timeControl, turkColor, fast } = setup
  const { base, increment } = parseTc(timeControl)
  const chess = useRef(new Chess())
  const gameId = useRef(`arena-${Date.now()}`)
  const [fen, setFen] = useState(chess.current.fen())
  const [sans, setSans] = useState<string[]>([])
  const [ucis, setUcis] = useState<string[]>([])
  const [clockLog, setClockLog] = useState<number[]>([])
  const [evals, setEvals] = useState<(Evaluation | null)[]>([])
  const [clocks, setClocks] = useState<Clocks>({ white: base * 1000, black: base * 1000, since: null })
  const [over, setOver] = useState<Over | null>(null)
  const [estimate, setEstimate] = useState<Estimate | null>(null)
  const [history, setHistory] = useState<[number, number, number][]>([])
  const [turkInfo, setTurkInfo] = useState<TurkMove | null>(null)
  const [sfInfo, setSfInfo] = useState<StockfishMove | null>(null)
  const [paused, setPaused] = useState(false)
  const [saved, setSaved] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [showElo, setShowElo] = useSetting('show.elo', true)
  const [showEval, setShowEval] = useSetting('show.eval', true)
  const [sound, setSound] = useSetting('sound', true)
  useEffect(() => setSoundEnabled(sound), [sound])
  useEffect(() => { preloadSounds(); play('start') }, [])

  const live = useRef({ clocks, over, paused })
  live.current = { clocks, over, paused }
  const turn = chess.current.turn()
  const names = { turk: `Turk (level ${level})`, sf: strengthName(strength) }
  const name = (side: 'w' | 'b') => (side === turkColor ? names.turk : names.sf)

  const finish = useCallback((o: Over) => {
    setClocks((c) => ({ ...c, since: null }))
    setOver(o)
    play('end')
  }, [])

  const applyMove = useCallback((uci: string) => {
    const game = chess.current
    const mover = game.turn()
    const plyIndex = game.history().length
    const played = game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] })
    const now = performance.now()
    const c = live.current.clocks
    let left = mover === 'w' ? c.white : c.black
    if (c.since !== null) left -= now - c.since - increment * 1000
    const next: Clocks = mover === 'w' ? { ...c, white: left } : { ...c, black: left }
    next.since = null   // the next move's clock starts when it's asked for
    setClocks(next)
    setSans((s) => [...s, played.san])
    setUcis((u) => [...u, played.lan])
    setClockLog((l) => [...l, Math.max(0, left) / 1000])
    setEvals((e) => [...e, null])
    setFen(game.fen())
    play(soundFor(played, game))

    const id = gameId.current
    const outcome = boardOutcome(game)
    const position = game.fen()
    ;(outcome ? Promise.resolve(terminalEval(position, game.isCheckmate())) : stockfish().evaluate(position))
      .then((evaluation) => {
        if (!evaluation || id !== gameId.current) return
        setEvals((e) => e.map((v, i) => (i === plyIndex ? evaluation : v)))
      })
    if (left <= 0 && plyIndex >= 2) {
      const winner = mover === 'w' ? 'b' : 'w'
      finish(canMate(game, winner)
        ? { result: winner === 'w' ? '1-0' : '0-1', termination: 'Time forfeit', reason: 'on time' }
        : { result: '1/2-1/2', termination: 'Time forfeit', reason: 'timeout vs insufficient material' })
    } else if (outcome) {
      finish({ ...outcome, termination: 'Normal' })
    }
  }, [increment, finish])

  // Ask whoever is to move. Runs once per position.
  useEffect(() => {
    if (over || paused) return
    const ply = sans.length
    const id = gameId.current
    const delay = fast ? 0 : 500
    const timer = setTimeout(() => {
      if (live.current.over || live.current.paused) return
      const started = ply >= 2      // as on lichess, the first moves are free
      const now = performance.now()
      if (started) setClocks((c) => ({ ...c, since: now }))
      const c = live.current.clocks
      const ask = turn === turkColor
        ? api.turkMove({ game_id: id, moves: ucis, level, clock_seconds: started ? (turn === 'w' ? c.white : c.black) / 1000 : null, increment })
            .then((a) => { setTurkInfo(a); return a.move })
        : api.stockfishMove({
            game_id: id, moves: ucis,
            elo: strength.kind === 'elo' ? strength.value : null,
            skill: strength.kind === 'skill' ? strength.value : null,
            white_clock: c.white / 1000, black_clock: c.black / 1000, increment,
          }).then((a) => { setSfInfo(a); return a.move })
      ask.then((uci) => {
        if (id === gameId.current && !live.current.over && chess.current.history().length === ply) applyMove(uci)
      }).catch((e: Error) => { setError(e.message); setPaused(true) })
    }, delay)
    return () => clearTimeout(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sans.length, over, paused])

  // Live Elo estimate, as on the play page.
  const analysed = useMemo(() => { const i = evals.findIndex((e) => e === null); return i === -1 ? evals.length : i }, [evals])
  const allAnalysed = analysed === sans.length
  const request = useRef(0)
  const [estimateIsFinal, setEstimateIsFinal] = useState(false)
  useEffect(() => {
    if (analysed < 2) return
    const final = over !== null && allAnalysed
    const number = ++request.current
    api.predict({
      time_control: timeControl, sans: sans.slice(0, analysed), evals: evals.slice(0, analysed).map((e) => e!.cp),
      clocks: clockLog.slice(0, analysed), result: final ? over!.result : null, termination: final ? over!.termination : null,
    }).then((answer) => {
      if (number !== request.current) return
      setEstimate(answer)
      setEstimateIsFinal(final)
      setHistory((h) => (h.length && h[h.length - 1][0] === analysed
        ? [...h.slice(0, -1), [analysed, answer.white, answer.black]] : [...h, [analysed, answer.white, answer.black]]))
    }).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysed, over, allAnalysed])

  // Save the finished game (opens in My games and Game review).
  const saving = useRef(false)
  useEffect(() => {
    if (!over || !allAnalysed || (sans.length >= 2 && !estimateIsFinal) || saving.current || !sans.length) return
    saving.current = true
    api.saveGame({
      mode: 'arena', white: name('w'), black: name('b'), time_control: timeControl,
      result: over.result, termination: over.termination, reason: over.reason, sans, ucis,
      evals: evals.map((e) => e?.cp ?? null), clocks: clockLog.map((c) => Math.round(c)), history,
      estimate: sans.length >= 2 ? estimate : null, turk_level: level,
    }).then((s) => setSaved(s.id)).catch((e: Error) => setError(`Could not save: ${e.message}`))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [over, allAnalysed, estimateIsFinal])

  const latestEval = (() => { for (let i = evals.length - 1; i >= 0; i--) if (evals[i]) return evals[i]; return null })()
  const lastUci = ucis[ucis.length - 1]
  const flipped = turkColor === 'b'
  const top: 'w' | 'b' = flipped ? 'w' : 'b'
  const bottom: 'w' | 'b' = flipped ? 'b' : 'w'
  const thinking = !over && !paused

  const player = (side: 'w' | 'b') => {
    const elo = estimate ? (side === 'w' ? estimate.white : estimate.black) : null
    const stats = estimate ? (side === 'w' ? estimate.white_stats : estimate.black_stats) : null
    return (
      <div className="player-row">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className={`color-dot ${side}`} />
            <span className="font-semibold truncate">{name(side)}</span>
            {thinking && turn === side && <span className="thinking">thinking</span>}
          </div>
          <div className="text-sm text-muted tabular-nums mt-0.5">
            {!(showElo || over) ? 'Elo hidden' : elo === null ? 'Elo after the first moves'
              : <>Predictor: <span className="text-ink font-semibold">{elo}</span>{estimate && !estimate.reliable && ' (early)'}
                {stats?.accuracy != null && <> · {Math.round(stats.accuracy)}% acc</>}
                {stats?.acpl != null && <> · ACPL {Math.round(stats.acpl)}</>}</>}
          </div>
        </div>
        <Clock clocks={clocks} side={side} turn={turn} active={!over && clocks.since !== null && turn === side} />
      </div>
    )
  }

  const status = over
    ? `${over.result === '1/2-1/2' ? 'Draw' : (over.result === '1-0') === (turkColor === 'w') ? 'Turk wins' : 'Stockfish wins'} · ${over.reason}`
    : paused ? 'Paused' : 'Playing'

  return (
    <div className="play-layout">
      <div className="board-column">
        {player(top)}
        <div className="board-with-bar">
          {showEval && <EvalBar evaluation={latestEval} flipped={flipped} thinking={analysed < sans.length} />}
          <div className="flex-1">
            <Board fen={fen} orientation={colorName(bottom)} turnColor={colorName(turn)} viewOnly
              lastMove={lastUci ? [lastUci.slice(0, 2), lastUci.slice(2, 4)] as Key[] : undefined}
              check={chess.current.inCheck()} />
          </div>
        </div>
        {player(bottom)}
      </div>
      <aside className="side-column">
        <Card className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-sm font-semibold">{names.turk} vs {names.sf}</div>
              <div className="text-xs text-muted">{tcLabel(timeControl)} {speed(timeControl)}{fast ? ' · fast-forward' : ''}</div>
            </div>
            <span className={`status ${over ? 'done' : ''}`}>{status}</span>
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-2">
            <Toggle label="Elo estimate" on={showElo} onChange={setShowElo} />
            <Toggle label="Eval bar" on={showEval} onChange={setShowEval} />
            <Toggle label="Sound" on={sound} onChange={setSound} />
          </div>
          <div className="flex flex-wrap gap-2">
            {!over && <Button onClick={() => setPaused((p) => !p)}>{paused ? 'Resume' : 'Pause'}</Button>}
            {over && <Button variant="primary" onClick={onRematch}>Rematch (swap colours)</Button>}
            <Button onClick={onNew}>New setup</Button>
            {saved && <Link to={`/review/${saved}`} className="btn btn-secondary">Game review</Link>}
          </div>
          {error && <p className="text-sm text-bad">{error}</p>}
        </Card>
        <div className="grid grid-cols-2 gap-3">
          <Card className="text-sm">
            <div className="font-semibold mb-1">Turk</div>
            {turkInfo ? (
              <dl className="stat-grid text-xs">
                <dt>Move</dt><dd>{turkInfo.san}</dd>
                <dt>Depth</dt><dd>{turkInfo.depth}</dd>
                <dt>Positions</dt><dd>{turkInfo.nodes.toLocaleString()}</dd>
                <dt>Time</dt><dd>{turkInfo.seconds.toFixed(2)}s</dd>
              </dl>
            ) : <p className="text-xs text-muted">Waiting…</p>}
          </Card>
          <Card className="text-sm">
            <div className="font-semibold mb-1">Stockfish</div>
            {sfInfo ? (
              <dl className="stat-grid text-xs">
                <dt>Move</dt><dd>{sfInfo.san}</dd>
                <dt>Depth</dt><dd>{sfInfo.depth ?? '–'}</dd>
                <dt>Positions</dt><dd>{sfInfo.nodes?.toLocaleString() ?? '–'}</dd>
                <dt>Time</dt><dd>{sfInfo.seconds.toFixed(2)}s</dd>
              </dl>
            ) : <p className="text-xs text-muted">Waiting…</p>}
          </Card>
        </div>
        <Card className="p-0 overflow-hidden">
          <MoveList sans={sans} current={sans.length - 1} />
        </Card>
        {(showElo || over) && history.length >= 2 && (
          <Card>
            <h3 className="font-semibold mb-2">What our Elo predictor thinks</h3>
            <EloChart history={history} height={140} />
          </Card>
        )}
      </aside>
    </div>
  )
}

// ============================================================
// Match & ladder (runs as experiments/ladder.py on the laptop)
// ============================================================

const ELO_CHOICES = [1320, 1500, 1600, 1800, 1900, 2000, 2200, 2500]
const SECONDS_PER_GAME: Record<number, number> = { 1: 10, 2: 25, 3: 70, 4: 150 }

function eloDiffText(score: number) {
  if (score <= 0) return 'below'
  if (score >= 1) return 'above'
  const diff = 400 * Math.log10(score / (1 - score))
  return `${diff >= 0 ? '+' : ''}${Math.round(diff)}`
}

function LadderPanel() {
  const navigate = useNavigate()
  const [levels, setLevels] = useSetting<number[]>('ladder.levels', [1])
  const [elos, setElos] = useSetting<number[]>('ladder.elos', [1320, 1600])
  const [games, setGames] = useSetting('ladder.games', 4)
  const [sfTime, setSfTime] = useSetting('ladder.sftime', 0.1)
  const [ladders, setLadders] = useState<Ladder[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [current, setCurrent] = useState<Ladder | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refreshList = useCallback(() => {
    api.ladders().then((list) => {
      setLadders(list)
      setSelected((s) => s ?? list[0]?.id ?? null)
    }).catch(() => {})
  }, [])
  useEffect(refreshList, [refreshList])

  // Poll the selected ladder while it runs.
  useEffect(() => {
    if (!selected) return
    let stop = false
    const load = () => api.ladder(selected).then((l) => {
      if (stop) return
      setCurrent(l)
      if (l.status === 'running') setTimeout(load, 2000)
      else refreshList()
    }).catch(() => {})
    void load()
    return () => { stop = true }
  }, [selected, refreshList])

  const toggle = <T,>(list: T[], value: T) => (list.includes(value) ? list.filter((v) => v !== value) : [...list, value].sort())
  const estimateSeconds = levels.reduce((sum, l) => sum + SECONDS_PER_GAME[l], 0) * elos.length * games
  const running = ladders.some((l) => l.status === 'running')

  const start = () => {
    setError(null)
    api.startLadder({ levels, elos, games, sf_time: sfTime })
      .then(({ id }) => { setSelected(id); setTimeout(refreshList, 500) })
      .catch((e: Error) => setError(e.message))
  }

  const review = (game: LadderGame) => {
    const parsed = new Chess()
    parsed.loadPgn(game.pgn)
    const turk = `Turk (level ${game.level})`, sf = `Stockfish ${game.stockfish_elo}`
    navigate('/review', { state: { source: {
      startFen: new Chess().fen(), sans: parsed.history(), clocks: parsed.history().map(() => null),
      timeControl: '300+0', result: game.result, termination: 'Normal',
      white: game.turk_white ? turk : sf, black: game.turk_white ? sf : turk,
    } } })
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[22rem_minmax(0,1fr)] items-start">
      <Card className="space-y-5">
        <section>
          <h2 className="section-label">Turk levels</h2>
          <div className="grid grid-cols-4 gap-2">
            {LEVELS.map((l) => (
              <button key={l.level} type="button" onClick={() => setLevels(toggle(levels, l.level))}
                className={`choice ${levels.includes(l.level) ? 'selected' : ''}`}>
                <span className="font-semibold">{l.level}</span><span className="text-[0.65rem] text-muted">{l.seconds}s</span>
              </button>
            ))}
          </div>
        </section>
        <section>
          <h2 className="section-label">Stockfish ratings</h2>
          <div className="grid grid-cols-4 gap-2">
            {ELO_CHOICES.map((e) => (
              <button key={e} type="button" onClick={() => setElos(toggle(elos, e))}
                className={`choice py-1.5 ${elos.includes(e) ? 'selected' : ''}`}><span className="text-sm tabular-nums">{e}</span></button>
            ))}
          </div>
        </section>
        <section className="grid grid-cols-2 gap-3 text-sm">
          <label className="space-y-1"><span className="section-label block">Games each</span>
            <input type="number" min={1} max={50} value={games} onChange={(e) => setGames(Number(e.target.value))} className="input w-full" />
          </label>
          <label className="space-y-1"><span className="section-label block">Stockfish s/move</span>
            <input type="number" min={0.01} max={2} step={0.05} value={sfTime} onChange={(e) => setSfTime(Number(e.target.value))} className="input w-full" />
          </label>
        </section>
        <p className="text-xs text-muted">
          {levels.length * elos.length * games} games, colours alternate. Roughly {Math.max(1, Math.round(estimateSeconds / 60))} min.
          Each game uses a fixed time per move (Turk at its level, Stockfish as above). It runs on the laptop in the background;
          you can leave this page.
        </p>
        <Button variant="primary" className="w-full" onClick={start} disabled={running || !levels.length || !elos.length}>
          {running ? 'A ladder is running…' : 'Start ladder'}
        </Button>
        {error && <p className="text-sm text-bad">{error}</p>}
        {ladders.length > 0 && (
          <div>
            <h2 className="section-label">Ladders</h2>
            <div className="space-y-1">
              {ladders.map((l) => (
                <button key={l.id} type="button" onClick={() => setSelected(l.id)}
                  className={`w-full text-left text-sm rounded-md px-2 py-1.5 ${l.id === selected ? 'bg-panel-2' : 'hover:bg-panel-2'}`}>
                  <span className="font-semibold">Levels {l.config.levels.join(', ')}</span>
                  <span className="text-muted"> vs {l.config.elos.join('/')} · {l.started.slice(5, 16)}</span>
                  <span className={`ml-1 text-xs ${l.status === 'running' ? 'text-accent' : 'text-muted'}`}>{l.status}</span>
                </button>
              ))}
            </div>
          </div>
        )}
      </Card>

      {current ? <LadderView ladder={current} onStop={() => api.stopLadder(current.id).catch(() => {})} onReview={review} />
        : <Card className="text-muted text-sm">No ladder yet. Pick levels and ratings and press Start.</Card>}
    </div>
  )
}

function LadderView({ ladder, onStop, onReview }: { ladder: Ladder; onStop: () => void; onReview: (g: LadderGame) => void }) {
  const played = ladder.games?.length ?? 0
  const levels = Object.keys(ladder.summary)
  const elos = ladder.config.elos
  const chart = elos.map((elo) => {
    const row: Record<string, number> = { elo }
    for (const level of levels) {
      const t = ladder.summary[level].per_elo[String(elo)]
      if (t) row[`Level ${level}`] = Math.round(t.score * 100)
    }
    return row
  })
  return (
    <div className="space-y-4 min-w-0">
      <Card className="space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold">Levels {ladder.config.levels.join(', ')} vs Stockfish {elos.join(', ')}</h3>
          {ladder.status === 'running' && <Button onClick={onStop}>Stop</Button>}
        </div>
        <div className="h-2 rounded-full bg-panel-2 overflow-hidden">
          <div className="h-full bg-accent transition-all" style={{ width: `${(played / ladder.total) * 100}%` }} />
        </div>
        <p className="text-xs text-muted">{played} / {ladder.total} games · {ladder.status} · Stockfish {ladder.config.sf_time}s per move</p>
      </Card>

      {levels.length > 0 && (
        <Card className="overflow-x-auto">
          <table className="table">
            <thead>
              <tr><th>Turk</th>{elos.map((e) => <th key={e} className="text-center">vs {e}</th>)}<th>Rating (95%)</th><th>Turk ACPL</th><th>Predictor says</th></tr>
            </thead>
            <tbody>
              {levels.map((level) => {
                const s = ladder.summary[level]
                return (
                  <tr key={level} className="cursor-default">
                    <td className="font-semibold">Level {level}</td>
                    {elos.map((e) => {
                      const t = s.per_elo[String(e)]
                      return (
                        <td key={e} className="text-center tabular-nums">
                          {t ? <><span className="text-good">{t.wins}</span>–<span className="text-muted">{t.draws}</span>–<span className="text-bad">{t.losses}</span>
                            <div className="text-xs text-muted">{Math.round(t.score * 100)}% ({eloDiffText(t.score)})</div></> : '·'}
                        </td>
                      )
                    })}
                    <td className="tabular-nums">
                      <span className="font-bold text-lg">{s.rating ?? '–'}</span>
                      <div className="text-xs text-muted">{s.low ?? '?'}–{s.high ?? '?'}</div>
                    </td>
                    <td className="tabular-nums">{s.turk_acpl ?? '–'}</td>
                    <td className="tabular-nums">{s.predicted_turk_mean ?? '–'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="text-xs text-muted mt-3">
            W–D–L from Turk's side. The % is Turk's score; in brackets, the rating gap that score implies (400·log₁₀(s/(1−s))).
            "Rating" is the single rating that best explains all results at once (maximum likelihood), with its 95% range;
            "?" means the games can't bound it yet (e.g. Turk won everything). "Predictor says" is our Elo model's average
            estimate of Turk from its moves alone (these games have no clock).
          </p>
        </Card>
      )}

      {levels.length > 0 && elos.length > 1 && (
        <Card>
          <h3 className="font-semibold mb-2">Turk's score against each Stockfish rating</h3>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={chart} margin={{ top: 5, right: 10, left: -10, bottom: 5 }}>
              <CartesianGrid stroke="var(--line)" vertical={false} />
              <XAxis dataKey="elo" tick={axisTick} stroke="var(--line)" />
              <YAxis domain={[0, 100]} unit="%" tick={axisTick} stroke="var(--line)" />
              <ReferenceLine y={50} stroke="var(--muted)" strokeDasharray="4 4" />
              <Tooltip {...tooltipStyle} formatter={(v) => `${v}%`} labelFormatter={(e) => `vs Stockfish ${e}`} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {levels.map((level, i) => (
                <Line key={level} dataKey={`Level ${level}`} stroke={SERIES[i % SERIES.length]} strokeWidth={2.5} dot={{ r: 4 }} isAnimationActive={false} connectNulls />
              ))}
            </LineChart>
          </ResponsiveContainer>
          <p className="text-xs text-muted">Where a line crosses 50% is roughly Turk's rating at that level.</p>
        </Card>
      )}

      {ladder.games && ladder.games.length > 0 && (
        <Card className="p-0 overflow-x-auto">
          <table className="table">
            <thead><tr><th>Game</th><th>Result</th><th>Moves</th><th>Turk ACPL</th><th>Predictor (Turk / SF)</th><th /></tr></thead>
            <tbody>
              {[...ladder.games].reverse().map((g, i) => (
                <tr key={i} className="cursor-default">
                  <td className="text-sm">L{g.level} {g.turk_white ? 'White' : 'Black'} vs SF {g.stockfish_elo}</td>
                  <td className={g.turk_score === 1 ? 'text-good' : g.turk_score === 0 ? 'text-bad' : 'text-muted'}>
                    {g.turk_score === 1 ? 'Turk won' : g.turk_score === 0 ? 'Stockfish won' : 'Draw'}
                  </td>
                  <td className="tabular-nums">{Math.ceil(g.plies / 2)}</td>
                  <td className="tabular-nums">{g.turk_acpl != null ? Math.round(g.turk_acpl) : '–'}</td>
                  <td className="tabular-nums">{g.predicted_turk} / {g.predicted_stockfish}</td>
                  <td><button type="button" className="btn btn-secondary text-xs py-1" onClick={() => onReview(g)}>Review</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  )
}
