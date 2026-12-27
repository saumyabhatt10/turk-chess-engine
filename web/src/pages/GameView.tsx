import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { GameReplay } from '../components/GameReplay'
import { Button, Card, copyText, downloadText } from '../components/ui'
import { api, type SavedGame } from '../lib/api'
import { label as tcLabel, speed } from '../lib/timeControls'
import { resultText } from './Games'

// Movetext only: "1. e4 e5 2. Nf3 ..."
function moveList(sans: string[]) {
  return sans.map((san, i) => (i % 2 === 0 ? `${i / 2 + 1}. ${san}` : san)).join(' ')
}

export default function GameView() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [game, setGame] = useState<SavedGame | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState<string | null>(null)

  useEffect(() => { api.game(id!).then(setGame).catch((e: Error) => setError(e.message)) }, [id])

  const copy = async (what: string, text: string) => {
    if (await copyText(text)) {
      setCopied(what)
      setTimeout(() => setCopied(null), 1500)
    }
  }

  if (error) return <Card className="text-bad">Could not load the game: {error}</Card>
  if (!game) return <p className="text-muted">Loading…</p>

  const header = (
    <Card>
      <Link to="/games" className="text-sm text-muted hover:text-ink">← My games</Link>
      <h1 className="text-xl font-bold mt-1">{resultText(game)} <span className="text-muted font-normal">· {game.reason}</span></h1>
      <p className="text-sm text-muted">
        {game.white} vs {game.black} · {tcLabel(game.time_control)} {speed(game.time_control)} ·{' '}
        {new Date(game.played_at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}
      </p>
    </Card>
  )

  return (
    <GameReplay
      sans={game.sans}
      evals={game.evals}
      clocks={game.clocks}
      history={game.history}
      estimate={game.estimate}
      whiteName={game.white}
      blackName={game.black}
      header={header}
      actions={(fen) => (
        <>
          <Button onClick={() => copy('pgn', game.pgn)}>{copied === 'pgn' ? 'Copied!' : 'Copy PGN'}</Button>
          <Button onClick={() => copy('moves', moveList(game.sans))}>{copied === 'moves' ? 'Copied!' : 'Copy moves'}</Button>
          <Button onClick={() => copy('fen', fen)}>{copied === 'fen' ? 'Copied!' : 'Copy FEN'}</Button>
          <Button onClick={() => downloadText(`game-${game.id}.pgn`, game.pgn)}>Download PGN</Button>
          <Button variant="primary" onClick={() => navigate(`/review/${game.id}`)}>Game review</Button>
          <Button onClick={() => navigate('/elo', { state: { text: game.pgn } })}>
            Send to Elo predictor
          </Button>
        </>
      )}
    />
  )
}
