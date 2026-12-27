import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Card } from '../components/ui'
import { api, type GameSummary } from '../lib/api'
import { label as tcLabel } from '../lib/timeControls'

export function resultText(game: { result: string; mode: string; white: string; black: string }) {
  if (game.result === '1/2-1/2') return 'Draw'
  const winner = game.result === '1-0' ? game.white : game.black
  return winner === 'You' ? 'You won' : `${winner.split(' (')[0]} won`
}

function when(iso: string) {
  const date = new Date(iso)
  return date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

// Every finished game, newest first (saved by the server in saved_games/).
export default function Games() {
  const [games, setGames] = useState<GameSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const navigate = useNavigate()

  useEffect(() => { api.games().then(setGames).catch((e: Error) => setError(e.message)) }, [])

  return (
    <div className="mx-auto max-w-5xl">
      <h1 className="page-title">My games</h1>
      <p className="text-muted mb-6">Every game finished on this laptop, vs Turk or a friend. Click one to replay it.</p>
      {error && <Card className="text-bad">Could not load games: {error}</Card>}
      {games && games.length === 0 && (
        <Card className="text-center py-10">
          <p className="text-muted mb-3">No games yet.</p>
          <Link to="/play/turk" className="btn btn-primary">Play Turk</Link>
        </Card>
      )}
      {games && games.length > 0 && (
        <Card className="p-0 overflow-x-auto">
          <table className="table">
            <thead>
              <tr>
                <th>Players</th><th>Result</th><th>Time</th><th>Moves</th><th>Est. Elo (W / B)</th><th>Played</th><th />
              </tr>
            </thead>
            <tbody>
              {games.map((g) => (
                <tr key={g.id} onClick={() => navigate(`/games/${g.id}`)}>
                  <td>
                    <div className="flex items-center gap-1.5"><span className="color-dot w" />{g.white}</div>
                    <div className="flex items-center gap-1.5"><span className="color-dot b" />{g.black}</div>
                  </td>
                  <td>
                    <div className="font-semibold">{resultText(g)}</div>
                    <div className="text-xs text-muted">{g.result} · {g.reason}</div>
                  </td>
                  <td className="tabular-nums">{tcLabel(g.time_control)}</td>
                  <td className="tabular-nums">{Math.ceil(g.plies / 2)}</td>
                  <td className="tabular-nums">{g.white_elo != null ? `${g.white_elo} / ${g.black_elo}` : '—'}</td>
                  <td className="text-muted whitespace-nowrap">{when(g.played_at)}</td>
                  <td>
                    <button type="button" className="btn btn-secondary text-xs py-1"
                      onClick={(e) => { e.stopPropagation(); navigate(`/review/${g.id}`) }}>
                      Review
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  )
}
