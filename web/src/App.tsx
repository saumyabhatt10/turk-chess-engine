import { lazy, Suspense, useRef } from 'react'
import { NavLink, Route, Routes } from 'react-router-dom'
import Home from './pages/Home'
import Play from './pages/Play'
import Games from './pages/Games'
import GameView from './pages/GameView'
import { TurkCabinet, useTurkEasterEgg } from './components/TurkCabinet'

// The explainer pages carry charts; load them only when opened.
const EloPredictor = lazy(() => import('./pages/EloPredictor'))
const HowTurk = lazy(() => import('./pages/HowTurk'))
const HowElo = lazy(() => import('./pages/HowElo'))
const Review = lazy(() => import('./pages/Review'))
const Arena = lazy(() => import('./pages/Arena'))

const LINKS = [
  ['/play/turk', 'Play Turk'],
  ['/play/friend', 'Play a friend'],
  ['/arena', 'Turk vs Stockfish'],
  ['/elo', 'Elo predictor'],
  ['/games', 'My games'],
  ['/how-turk', 'How Turk works'],
  ['/how-elo', 'How the predictor works'],
] as const

export default function App() {
  const [eggOpen, setEggOpen] = useTurkEasterEgg()
  // 7 clicks on the logo within 3 seconds also opens the cabinet.
  const logoClicks = useRef<number[]>([])
  const onLogoClick = () => {
    const now = Date.now()
    logoClicks.current = [...logoClicks.current.filter((t) => now - t < 3000), now]
    if (logoClicks.current.length >= 7) { logoClicks.current = []; setEggOpen(true) }
  }

  return (
    <>
      {eggOpen && <TurkCabinet onClose={() => setEggOpen(false)} />}
      <nav className="nav">
        <div className="nav-inner">
          <NavLink to="/" onClick={onLogoClick} className="flex items-center gap-2 font-extrabold text-lg mr-2 shrink-0">
            <img src="/pieces/wN.png" alt="" className="w-7 h-7" />
            Turk
          </NavLink>
          <div className="flex gap-1 overflow-x-auto">
            {LINKS.map(([to, text]) => (
              <NavLink key={to} to={to} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
                {text}
              </NavLink>
            ))}
          </div>
        </div>
      </nav>
      <main className="page">
        <Suspense fallback={<p className="text-muted">Loading…</p>}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/play/:mode" element={<Play />} />
            <Route path="/elo" element={<EloPredictor />} />
            <Route path="/games" element={<Games />} />
            <Route path="/games/:id" element={<GameView />} />
            <Route path="/arena" element={<Arena />} />
            <Route path="/review" element={<Review />} />
            <Route path="/review/:id" element={<Review />} />
            <Route path="/how-turk" element={<HowTurk />} />
            <Route path="/how-elo" element={<HowElo />} />
            <Route path="*" element={<p className="text-muted">Page not found.</p>} />
          </Routes>
        </Suspense>
      </main>
    </>
  )
}
