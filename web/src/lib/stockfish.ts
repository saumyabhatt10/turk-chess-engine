// Stockfish 19 (WebAssembly, single-threaded) running in the browser in
// a Web Worker, so the page never freezes while it thinks.
//
// It judges every move, like lichess's [%eval] tags in the training
// data: the eval bar shows it, and the Elo model turns the evals into
// accuracy / ACPL / blunders. Same depth as the pygame board (16).

export const ANALYSIS_DEPTH = 16

// Evals are capped at +-10 pawns like the training data; a forced mate
// counts as the cap.
export const EVAL_CAP = 1000

export interface Evaluation {
  cp: number            // centipawns from White's view, capped
  mate: number | null   // moves to mate from White's view (+ White mates), else null
  best: string | null   // best move (UCI)
  pv?: string[]         // the line Stockfish expects (UCI), best move first
  depth: number
}

interface Job {
  fen: string
  depth: number
  resolve: (e: Evaluation | null) => void
}

class Engine {
  private worker: Worker
  private queue: Job[] = []
  private current: Job | null = null
  private latest: Evaluation = { cp: 0, mate: null, best: null, depth: 0 }
  private ready: Promise<void>

  constructor() {
    this.worker = new Worker('/stockfish/stockfish-19-single.js')
    this.ready = new Promise((resolve) => {
      const onReady = (event: MessageEvent) => {
        if (String(event.data).startsWith('readyok')) {
          this.worker.removeEventListener('message', onReady)
          resolve()
        }
      }
      this.worker.addEventListener('message', onReady)
    })
    this.worker.addEventListener('message', (event) => this.onLine(String(event.data)))
    this.worker.postMessage('uci')
    this.worker.postMessage('setoption name Hash value 64')
    this.worker.postMessage('isready')
  }

  private onLine(line: string) {
    const job = this.current
    if (!job) return
    if (line.startsWith('info') && line.includes(' score ')) {
      const depth = Number(/ depth (\d+)/.exec(line)?.[1] ?? 0)
      const whiteToMove = job.fen.split(' ')[1] === 'w'
      const sign = whiteToMove ? 1 : -1
      const cp = /score cp (-?\d+)/.exec(line)
      const mate = /score mate (-?\d+)/.exec(line)
      // A bound ("lowerbound"/"upperbound") is a half-finished answer; skip it.
      if (line.includes('bound')) return
      const pv = / pv (.+)$/.exec(line)?.[1].trim().split(' ') ?? []
      if (cp) {
        const value = sign * Number(cp[1])
        this.latest = { cp: Math.max(-EVAL_CAP, Math.min(EVAL_CAP, value)), mate: null, best: pv[0] ?? null, pv, depth }
      } else if (mate) {
        const moves = sign * Number(mate[1])
        this.latest = { cp: moves > 0 ? EVAL_CAP : -EVAL_CAP, mate: moves, best: pv[0] ?? null, pv, depth }
      }
    } else if (line.startsWith('bestmove')) {
      const best = line.split(' ')[1]
      job.resolve({ ...this.latest, best: best && best !== '(none)' ? best : null })
      this.current = null
      this.next()
    }
  }

  private next() {
    if (this.current || this.queue.length === 0) return
    const job = this.queue.shift()!
    this.current = job
    this.latest = { cp: 0, mate: null, best: null, depth: 0 }
    // A finished game (mate / stalemate) has no moves to search: Stockfish
    // answers "bestmove (none)" with a "mate 0" or "cp 0" score.
    this.worker.postMessage(`position fen ${job.fen}`)
    this.worker.postMessage(`go depth ${job.depth}`)
  }

  async evaluate(fen: string, depth = ANALYSIS_DEPTH): Promise<Evaluation | null> {
    await this.ready
    return new Promise((resolve) => {
      this.queue.push({ fen, depth, resolve })
      this.next()
    })
  }

  /** Drop waiting positions (e.g. a new game started). The running one finishes. */
  clear() {
    for (const job of this.queue) job.resolve(null)
    this.queue = []
  }
}

let engine: Engine | null = null

export function stockfish() {
  if (!engine) engine = new Engine()
  return engine
}

// Checkmate positions: Stockfish reports "mate 0" from the mated side's
// view. Turn that into the cap for the winner.
export function terminalEval(fen: string, isCheckmate: boolean): Evaluation {
  if (!isCheckmate) return { cp: 0, mate: null, best: null, depth: 0 }
  const whiteToMove = fen.split(' ')[1] === 'w'
  return { cp: whiteToMove ? -EVAL_CAP : EVAL_CAP, mate: 0, best: null, depth: 0 }
}
