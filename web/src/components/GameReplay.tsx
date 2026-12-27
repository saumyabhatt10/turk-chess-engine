import { Chess } from 'chess.js'
import type { Key } from 'chessground/types'
import { useEffect, useMemo, useState, type ReactNode } from 'react'
import type { Estimate } from '../lib/api'
import { colorName } from '../lib/chess'
import { formatClock } from '../lib/timeControls'
import { Board } from './Board'
import { EloChart } from './EloChart'
import { EvalBar } from './EvalBar'
import { EvalChart } from './EvalChart'
import { MoveList } from './MoveList'
import { Reasons } from './Reasons'
import { Button, Card } from './ui'

interface Props {
  startFen?: string
  sans: string[]
  /** SAN with lichess-style ?!/?/?? marks, if known. */
  shownSans?: string[]
  evals: (number | null)[]
  clocks?: (number | null)[]
  history: [number, number, number][]
  estimate: Estimate | null
  whiteName: string
  blackName: string
  /** Extra buttons etc. under the move list; gets the FEN on the board. */
  actions?: (fen: string) => ReactNode
  header?: ReactNode
}

// Replays a finished game: board, move list, eval graph, Elo graph and
// the model's reasons. Used by My games and the Elo predictor page.
export function GameReplay(props: Props) {
  const { sans, evals, estimate } = props

  const positions = useMemo(() => {
    const chess = new Chess(props.startFen)
    const firstSide = chess.turn()
    const fens = [chess.fen()]
    const moves: string[] = []
    const checks = [false]
    for (const san of sans) {
      const move = chess.move(san)
      fens.push(chess.fen())
      moves.push(move.lan)
      checks.push(chess.inCheck())
    }
    return { fens, moves, checks, firstSide }
  }, [props.startFen, sans])

  const [ply, setPly] = useState(sans.length - 1)   // -1 = start position
  const [flipped, setFlipped] = useState(false)
  const go = (p: number) => setPly(Math.max(-1, Math.min(sans.length - 1, p)))

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement
      if (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA') return
      if (event.key === 'ArrowLeft') go(ply - 1)
      else if (event.key === 'ArrowRight') go(ply + 1)
      else if (event.key === 'ArrowUp') go(-1)
      else if (event.key === 'ArrowDown') go(sans.length - 1)
      else if (event.key === 'f') setFlipped((f) => !f)
      else return
      event.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const fen = positions.fens[ply + 1]
  const uci = ply >= 0 ? positions.moves[ply] : undefined
  const lastMove = uci ? [uci.slice(0, 2), uci.slice(2, 4)] as Key[] : undefined
  const cp = ply >= 0 ? evals[ply] : 20
  const turn = fen.split(' ')[1] as 'w' | 'b'

  const clockOf = (side: 'w' | 'b') => {
    if (!props.clocks) return null
    // The side's clock after its latest move at or before this ply.
    for (let i = ply; i >= 0; i--) {
      const mover = (i % 2 === 0) === (positions.firstSide === 'w') ? 'w' : 'b'
      if (mover === side && props.clocks[i] != null) return props.clocks[i]!
    }
    return null
  }

  const playerLine = (side: 'w' | 'b') => {
    const clock = clockOf(side)
    const stats = estimate ? (side === 'w' ? estimate.white_stats : estimate.black_stats) : null
    return (
      <div className="player-row">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className={`color-dot ${side}`} />
            <span className="font-semibold truncate">{side === 'w' ? props.whiteName : props.blackName}</span>
          </div>
          {estimate && (
            <div className="text-sm text-muted tabular-nums">
              Est. <span className="text-ink font-semibold">{side === 'w' ? estimate.white : estimate.black}</span>
              {stats?.accuracy != null && <> · {Math.round(stats.accuracy)}% acc</>}
              {stats?.acpl != null && <> · ACPL {Math.round(stats.acpl)}</>}
            </div>
          )}
        </div>
        {clock !== null && <div className="clock">{formatClock(clock * 1000)}</div>}
      </div>
    )
  }

  const top: 'w' | 'b' = flipped ? 'w' : 'b'
  const bottom: 'w' | 'b' = flipped ? 'b' : 'w'

  return (
    <div className="play-layout">
      <div className="board-column">
        {playerLine(top)}
        <div className="board-with-bar">
          <EvalBar evaluation={cp == null ? null : { cp, mate: null, best: null, depth: 0 }} flipped={flipped} />
          <div className="flex-1">
            <Board fen={fen} orientation={colorName(bottom)} turnColor={colorName(turn)}
              lastMove={lastMove} check={positions.checks[ply + 1]} viewOnly />
          </div>
        </div>
        {playerLine(bottom)}
      </div>

      <aside className="side-column">
        {props.header}
        <Card className="p-0 overflow-hidden">
          <div className="px-2 pt-2">
            <EvalChart evals={evals} current={ply} onSelect={go} height={90} />
          </div>
          <MoveList sans={props.shownSans ?? sans} current={ply} onSelect={go} />
          <div className="move-controls">
            <Button variant="ghost" title="Start (↑)" onClick={() => go(-1)}>⏮</Button>
            <Button variant="ghost" title="Back (←)" onClick={() => go(ply - 1)}>◀</Button>
            <Button variant="ghost" title="Forward (→)" onClick={() => go(ply + 1)}>▶</Button>
            <Button variant="ghost" title="End (↓)" onClick={() => go(sans.length - 1)}>⏭</Button>
            <Button variant="ghost" title="Flip board (F)" onClick={() => setFlipped((f) => !f)}>⇅</Button>
          </div>
          {props.actions && <div className="flex flex-wrap gap-2 p-3 border-t border-line">{props.actions(fen)}</div>}
        </Card>

        {props.history.length >= 2 && (
          <Card>
            <h3 className="font-semibold mb-2">Elo estimate, move by move</h3>
            <EloChart history={props.history} height={150} />
          </Card>
        )}

        {estimate?.white_reasons && (
          <Card>
            <h3 className="font-semibold">Why these numbers?</h3>
            <p className="text-xs text-muted mb-3">
              What pushed each estimate up or down from the model's average, in Elo points.
            </p>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
              <div>
                <div className="text-sm font-semibold mb-1">{props.whiteName}: {estimate.white}</div>
                <Reasons reasons={estimate.white_reasons} average={estimate.average} />
              </div>
              <div>
                <div className="text-sm font-semibold mb-1">{props.blackName}: {estimate.black}</div>
                <Reasons reasons={estimate.black_reasons!} average={estimate.average} />
              </div>
            </div>
          </Card>
        )}
      </aside>
    </div>
  )
}
