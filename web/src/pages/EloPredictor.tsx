import { useEffect, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { GameReplay } from '../components/GameReplay'
import { Button, Card, copyText } from '../components/ui'
import { api, type PgnAnalysis } from '../lib/api'
import { label as tcLabel, speed } from '../lib/timeControls'

const EXAMPLE = `[Event "Example"]
[TimeControl "180+2"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4 6. cxd4 Bb4+ 7. Bd2 Bxd2+
8. Nbxd2 d5 9. exd5 Nxd5 10. Qb3 Nce7 11. O-O O-O 12. Rfe1 c6 13. a4 Qb6
14. Qxb6 axb6 15. Ne4 Nf5 16. Nc3 Nxc3 17. bxc3 Be6 18. Bxe6 fxe6 19. Rxe6 Rxa4
20. Rxa4 b5 21. Ra7 Rb8 22. Ree7 b4 23. cxb4 Nxd4 24. Nxd4 c5 25. Rxg7+ Kf8
26. Rxh7 1-0`

// Paste any game and the model rates both players.
export default function EloPredictor() {
  const location = useLocation()
  const sent = (location.state as { text?: string } | null)?.text
  const [text, setText] = useState(sent ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [analysis, setAnalysis] = useState<PgnAnalysis | null>(null)
  const [copied, setCopied] = useState(false)
  const navigate = useNavigate()

  const rate = async (input = text) => {
    setBusy(true)
    setError(null)
    try {
      setAnalysis(await api.ratePgn(input))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  // A game sent from My games is rated straight away.
  useEffect(() => { if (sent) void rate(sent) }, [sent]) // eslint-disable-line react-hooks/exhaustive-deps

  if (analysis) {
    const white = analysis.white_name ?? 'White'
    const black = analysis.black_name ?? 'Black'
    const real = analysis.white_rating && analysis.black_rating
    return (
      <GameReplay
        startFen={analysis.start_fen}
        sans={analysis.sans}
        shownSans={analysis.glyph_sans}
        evals={analysis.evals}
        clocks={analysis.clocks.some((c) => c !== null) ? analysis.clocks : undefined}
        history={analysis.history}
        estimate={analysis}
        whiteName={white}
        blackName={black}
        header={(
          <Card className="space-y-2">
            <button type="button" className="text-sm text-muted hover:text-ink" onClick={() => setAnalysis(null)}>
              ← Rate another game
            </button>
            <h1 className="text-xl font-bold">Estimated ratings</h1>
            <div className="grid grid-cols-2 gap-3">
              {(['w', 'b'] as const).map((side) => (
                <div key={side} className="rounded-lg bg-panel-2 p-3 text-center">
                  <div className="text-xs text-muted flex items-center justify-center gap-1.5">
                    <span className={`color-dot ${side}`} />{side === 'w' ? white : black}
                  </div>
                  <div className="text-3xl font-bold tabular-nums">{side === 'w' ? analysis.white : analysis.black}</div>
                  {real && <div className="text-xs text-muted">real: {side === 'w' ? analysis.white_rating : analysis.black_rating}</div>}
                </div>
              ))}
            </div>
            <p className="text-xs text-muted">
              {tcLabel(analysis.time_control)} · {speed(analysis.time_control)} model · result {analysis.result ?? 'unfinished'}
              {!analysis.reliable && ' · short game: the estimate is rough'}
            </p>
            {analysis.notes.map((note) => <p key={note} className="text-xs text-muted">• {note}</p>)}
          </Card>
        )}
        actions={(fen) => (
          <>
            <Button variant="primary" onClick={() => navigate('/review', { state: { source: {
              startFen: analysis.start_fen, sans: analysis.sans, clocks: analysis.clocks,
              timeControl: analysis.time_control, result: analysis.result, termination: analysis.termination,
              white, black,
            } } })}>
              Game review
            </Button>
            <Button onClick={async () => { setCopied(await copyText(fen)); setTimeout(() => setCopied(false), 1500) }}>
              {copied ? 'Copied!' : 'Copy FEN'}
            </Button>
          </>
        )}
      />
    )
  }

  return (
    <div className="mx-auto max-w-3xl">
      <h1 className="page-title">Elo predictor</h1>
      <p className="text-muted mb-6">
        Paste a game and the model estimates both players' ratings from how they played: move accuracy
        (judged by Stockfish), mistakes, clock use and more. <Link to="/how-elo" className="text-accent hover:underline">How it works →</Link>
      </p>
      <Card className="space-y-3">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={'Paste a PGN (lichess / chess.com export), a move list like "1. e4 e5 2. Nf3 Nc6", UCI moves, or a FEN line followed by moves.'}
          className="w-full h-64 rounded-lg bg-panel-2 border border-line p-3 font-mono text-sm resize-y"
          spellCheck={false}
        />
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="primary" onClick={() => rate()} disabled={busy || !text.trim()}>
            {busy ? 'Analysing with Stockfish…' : 'Estimate ratings'}
          </Button>
          <Button onClick={() => setText(EXAMPLE)} disabled={busy}>Load an example</Button>
          <Link to="/games" className="btn btn-ghost">Pick from My games</Link>
        </div>
        {busy && <p className="text-sm text-muted">Stockfish judges every move at depth 16; a 40-move game takes about half a minute.</p>}
        {error && <p className="text-sm text-bad">{error}</p>}
        <p className="text-xs text-muted">
          PGNs with clock times ([%clk]) give the best estimate. Lichess exports with evaluations ([%eval]) skip the Stockfish step.
        </p>
      </Card>
    </div>
  )
}
