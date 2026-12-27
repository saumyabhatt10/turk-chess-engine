import { Link } from 'react-router-dom'

const CARDS = [
  {
    to: '/play/turk', title: 'Play vs Turk', tag: 'Engine',
    text: 'Our chess engine, built from scratch: minimax, alpha-beta pruning, move ordering, quiescence search and a transposition table.',
  },
  {
    to: '/play/friend', title: 'Play a friend', tag: 'Live Elo',
    text: 'Two players, one screen. The Elo predictor rates both of you after every move.',
  },
  {
    to: '/elo', title: 'Elo predictor', tag: 'Machine learning',
    text: 'Paste any game (PGN or a move list) and the model estimates both players\' ratings, and says why.',
  },
  {
    to: '/games', title: 'My games', tag: 'History',
    text: 'Every game you finish here is saved. Replay it, copy the PGN or FEN, or send it to the predictor.',
  },
]

export default function Home() {
  return (
    <div className="space-y-12">
      <section className="grid items-center gap-10 lg:grid-cols-[1.1fr_1fr] pt-6">
        <div>
          <p className="section-label text-accent!">ML + FAI project</p>
          <h1 className="text-5xl font-extrabold tracking-tight leading-tight">
            A chess engine and an Elo predictor, <span className="text-accent">built from scratch.</span>
          </h1>
          <p className="text-muted text-lg mt-4 max-w-xl">
            <strong className="text-ink">Turk</strong> decides which move to play by searching ahead.
            The <strong className="text-ink">Elo predictor</strong> watches how people play and estimates
            their rating from a single game, trained on half a million lichess games.
          </p>
          <div className="flex flex-wrap gap-3 mt-6">
            <Link to="/play/turk" className="btn btn-primary text-base px-6 py-3">Play Turk</Link>
            <Link to="/how-turk" className="btn btn-secondary text-base px-6 py-3">How it works</Link>
          </div>
        </div>
        <div className="hero-board" aria-hidden>
          {Array.from({ length: 64 }, (_, i) => {
            const piece = HERO[i]
            return (
              <div key={i} className={(Math.floor(i / 8) + i) % 2 ? 'dark' : 'light'}>
                {piece && <img src={`/pieces/${piece}.png`} alt="" />}
              </div>
            )
          })}
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2">
        {CARDS.map((card) => (
          <Link key={card.to} to={card.to} className="card group hover:border-accent transition-colors">
            <span className="text-xs font-bold uppercase tracking-wider text-accent">{card.tag}</span>
            <h2 className="text-xl font-bold mt-1 group-hover:text-accent-strong">{card.title} →</h2>
            <p className="text-muted mt-1">{card.text}</p>
          </Link>
        ))}
      </section>

      <section className="grid gap-4 sm:grid-cols-2">
        <Link to="/how-turk" className="card hover:border-accent transition-colors">
          <h2 className="text-lg font-bold">How Turk works</h2>
          <p className="text-muted">From "look at every move" to searching 6 moves deep in a few seconds, with the numbers to show it.</p>
        </Link>
        <Link to="/how-elo" className="card hover:border-accent transition-colors">
          <h2 className="text-lg font-bold">How the Elo predictor works</h2>
          <p className="text-muted">The data, the features, the five models we compared, and what the model actually looks at.</p>
        </Link>
      </section>
    </div>
  )
}

// A position from an Italian game, for decoration.
const HERO: Record<number, string> = {
  0: 'bR', 2: 'bB', 3: 'bQ', 4: 'bK', 7: 'bR',
  8: 'bP', 9: 'bP', 10: 'bP', 11: 'bP', 13: 'bP', 14: 'bP', 15: 'bP',
  18: 'bN', 21: 'bN',
  26: 'bB', 28: 'bP',
  34: 'wB', 36: 'wP',
  45: 'wN',
  48: 'wP', 49: 'wP', 50: 'wP', 51: 'wP', 53: 'wP', 54: 'wP', 55: 'wP',
  56: 'wR', 57: 'wN', 58: 'wB', 59: 'wQ', 62: 'wK', 61: 'wR',
}
