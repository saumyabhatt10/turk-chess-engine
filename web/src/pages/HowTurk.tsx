import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Callout, ExplainerLayout, Figure, SERIES, Section, Stats, axisTick, tooltipStyle } from '../components/Explainer'
import { TurkLab } from '../components/TurkLab'
import { VsStockfish } from '../components/VsStockfish'
import { LEVELS } from './Play'

// ============================================================
// Data: measured by engine/benchmark.py, served by the Python server
// ============================================================

interface DepthRow { depth: number; move: string; score: number; nodes: number; seconds: number }
interface LevelRow { budget: number; depth: number; nodes: number; seconds: number; move: string }
interface Benchmark {
  nodes_by_depth: Record<string, Record<string, DepthRow[]>>
  levels: Record<string, LevelRow[]>
  measured_at: string
}
interface Tables { values: Record<string, number>; tables: Record<string, number[]> }

const SECTIONS = [
  { id: 'overview', title: 'What Turk is' },
  { id: 'evaluation', title: 'Judging a position' },
  { id: 'minimax', title: 'Minimax' },
  { id: 'alphabeta', title: 'Alpha-beta pruning' },
  { id: 'ordering', title: 'Move ordering' },
  { id: 'quiescence', title: 'Quiescence search' },
  { id: 'deepening', title: 'Iterative deepening & time' },
  { id: 'tt', title: 'Transposition table' },
  { id: 'lab', title: "Turk's lab (try it)" },
  { id: 'strength', title: 'How strong is it?' },
  { id: 'vs-stockfish', title: 'Turk vs Stockfish' },
]

// ============================================================
// Figures
// ============================================================

function PieceSquareTables({ data }: { data: Tables }) {
  const names = Object.keys(data.tables)
  const [piece, setPiece] = useState('knight')
  const table = data.tables[piece]
  const max = Math.max(...table.map(Math.abs), 1)
  return (
    <Figure
      title="Where Turk likes its pieces"
      caption="Bonus (green) or penalty (red) in centipawns for a white piece on each square; Black uses the same table mirrored. Knights love the centre and hate the rim; the king hides in the corner until the endgame, then walks to the middle."
    >
      <div className="flex flex-wrap gap-1.5 mb-3">
        {names.map((name) => (
          <button key={name} type="button" onClick={() => setPiece(name)}
            className={`px-2.5 py-1 rounded-md text-xs font-semibold ${name === piece ? 'bg-accent text-white' : 'bg-panel-2 text-muted hover:text-ink'}`}>
            {name}{data.values[name] !== undefined ? ` (${data.values[name]})` : ''}
          </button>
        ))}
      </div>
      <div className="grid grid-cols-8 max-w-sm mx-auto rounded overflow-hidden">
        {Array.from({ length: 64 }, (_, i) => {
          // Draw rank 8 at the top: table index = square (a1 = 0).
          const rank = 7 - Math.floor(i / 8), file = i % 8
          const value = table[rank * 8 + file]
          const strength = Math.abs(value) / max
          const color = value >= 0 ? `rgba(129,182,76,${0.15 + 0.85 * strength})` : `rgba(232,112,95,${0.15 + 0.85 * strength})`
          return (
            <div key={i} className="aspect-square grid place-items-center text-[0.65rem] font-semibold tabular-nums"
              style={{ background: value === 0 ? 'var(--panel-2)' : color }}>
              {value}
            </div>
          )
        })}
      </div>
    </Figure>
  )
}

function MinimaxTree() {
  const [prune, setPrune] = useState(false)
  // Root (Turk, maximising) -> 3 replies (opponent, minimising) -> 2 leaves each.
  const groups = [{ x: 120, leaves: [3, 5] }, { x: 300, leaves: [2, 9] }, { x: 480, leaves: [1, 8] }]
  const pruned = (g: number, l: number) => prune && g > 0 && l === 1
  const minValue = (g: number) => (prune && g > 0 ? `≤${groups[g].leaves[0]}` : String(Math.min(...groups[g].leaves)))
  return (
    <Figure
      title="A tiny game tree"
      caption={prune
        ? 'With alpha-beta: after the first branch Turk is guaranteed 3. In the second branch the opponent can already force 2 (< 3), so the 9 never needs to be looked at; same for the 8. Same answer, fewer positions.'
        : 'Minimax: the opponent picks the smallest value under each of its nodes (3, 2, 1), then Turk picks the largest of those: 3. Every leaf is evaluated.'}
    >
      <div className="flex gap-2 mb-2">
        <button type="button" onClick={() => setPrune(false)} className={`px-3 py-1 rounded-md text-xs font-semibold ${!prune ? 'bg-accent text-white' : 'bg-panel-2 text-muted'}`}>Minimax</button>
        <button type="button" onClick={() => setPrune(true)} className={`px-3 py-1 rounded-md text-xs font-semibold ${prune ? 'bg-accent text-white' : 'bg-panel-2 text-muted'}`}>Alpha-beta</button>
      </div>
      <svg viewBox="0 0 600 250" className="w-full">
        <g fontSize="13" fontWeight="700" textAnchor="middle">
          {groups.map((g, gi) => (
            <g key={gi}>
              <line x1={300} y1={42} x2={g.x} y2={110} stroke="var(--line)" strokeWidth={2} />
              {g.leaves.map((leaf, li) => {
                const x = g.x - 45 + li * 90
                const off = pruned(gi, li)
                return (
                  <g key={li} opacity={off ? 0.25 : 1}>
                    <line x1={g.x} y1={132} x2={x} y2={196} stroke="var(--line)" strokeWidth={2} strokeDasharray={off ? '4 4' : undefined} />
                    <rect x={x - 20} y={196} width={40} height={30} rx={6} fill="var(--panel-2)" stroke="var(--line)" />
                    <text x={x} y={216} fill="var(--ink)">{off ? '✂' : leaf}</text>
                  </g>
                )
              })}
              <circle cx={g.x} cy={120} r={22} fill="var(--panel-2)" stroke="#e8705f" strokeWidth={2} />
              <text x={g.x} y={125} fill="var(--ink)">{minValue(gi)}</text>
            </g>
          ))}
          <circle cx={300} cy={32} r={24} fill="var(--panel-2)" stroke="var(--accent)" strokeWidth={2} />
          <text x={300} y={37} fill="var(--ink)">3</text>
          <text x={350} y={22} fill="var(--accent)" fontSize="11" textAnchor="start">Turk: max</text>
          <text x={540} y={110} fill="#e8705f" fontSize="11">opponent: min</text>
          <text x={560} y={246} fill="var(--muted)" fontSize="11">evaluations</text>
        </g>
      </svg>
    </Figure>
  )
}

function NodesChart({ bench }: { bench: Benchmark }) {
  const positions = Object.keys(bench.nodes_by_depth)
  const [position, setPosition] = useState(positions[1] ?? positions[0])
  const searches = Object.keys(bench.nodes_by_depth[position])
  const depths = Math.max(...searches.map((s) => bench.nodes_by_depth[position][s].length))
  const data = Array.from({ length: depths }, (_, i) => {
    const row: Record<string, number> = { depth: i + 1 }
    for (const s of searches) {
      const r = bench.nodes_by_depth[position][s][i]
      if (r) row[s] = r.nodes
    }
    return row
  })
  return (
    <Figure
      title="Positions searched to reach each depth (log scale)"
      caption={<>Each grid line is 10× more positions. Plain minimax grows ~30× per extra half-move; alpha-beta and move ordering bend the curve down. Quiescence deliberately adds positions back (it keeps searching captures past the horizon, to get the right answer), and the transposition table wins some of them back. Measured with <code>engine/benchmark.py</code> ({bench.measured_at}).</>}
    >
      <div className="flex flex-wrap gap-1.5 mb-3">
        {positions.map((p) => (
          <button key={p} type="button" onClick={() => setPosition(p)}
            className={`px-2.5 py-1 rounded-md text-xs font-semibold ${p === position ? 'bg-accent text-white' : 'bg-panel-2 text-muted hover:text-ink'}`}>{p}</button>
        ))}
      </div>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={data} margin={{ top: 5, right: 10, left: 5, bottom: 5 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey="depth" tick={axisTick} stroke="var(--line)" label={{ value: 'search depth (half-moves)', position: 'insideBottom', offset: -2, fill: 'var(--muted)', fontSize: 11 }} />
          <YAxis scale="log" domain={[10, 'auto']} allowDataOverflow tick={axisTick} stroke="var(--line)"
            tickFormatter={(v) => (v >= 1e6 ? `${v / 1e6}M` : v >= 1e3 ? `${v / 1e3}k` : String(v))} />
          <Tooltip {...tooltipStyle} formatter={(v) => Number(v).toLocaleString()} labelFormatter={(d) => `Depth ${d}`} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {searches.map((s, i) => (
            <Line key={s} type="monotone" dataKey={s} stroke={SERIES[i % SERIES.length]} strokeWidth={2.5} dot={{ r: 3 }} isAnimationActive={false} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </Figure>
  )
}

function LevelsChart({ bench }: { bench: Benchmark }) {
  const positions = Object.keys(bench.levels)
  const data = LEVELS.map((level, i) => {
    const row: Record<string, number | string> = { level: `${level.level}. ${level.name} (${level.seconds}s)` }
    for (const p of positions) row[p] = bench.levels[p][i]?.depth ?? 0
    return row
  })
  return (
    <Figure title="How deep each level gets" caption="Deepest fully searched depth within each level's time budget, with the mid-depth stop. Quieter positions (fewer captures to settle) go deeper.">
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={data} margin={{ top: 5, right: 10, left: -10, bottom: 5 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey="level" tick={axisTick} stroke="var(--line)" />
          <YAxis allowDecimals={false} tick={axisTick} stroke="var(--line)" />
          <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {positions.map((p, i) => <Bar key={p} dataKey={p} fill={SERIES[i % SERIES.length]} radius={[4, 4, 0, 0]} isAnimationActive={false} />)}
        </BarChart>
      </ResponsiveContainer>
    </Figure>
  )
}

// ============================================================
// Page
// ============================================================

export default function HowTurk() {
  const [bench, setBench] = useState<Benchmark | null>(null)
  const [tables, setTables] = useState<Tables | null>(null)
  useEffect(() => {
    fetch('/api/results/engine').then((r) => (r.ok ? r.json() : null)).then(setBench).catch(() => {})
    fetch('/api/turk/tables').then((r) => r.json()).then(setTables).catch(() => {})
  }, [])

  return (
    <ExplainerLayout
      title="How Turk works"
      sections={SECTIONS}
      intro={<>Turk is the chess engine we wrote from scratch in Python. It decides on a move by
        imagining the moves that could follow and scoring where they lead. No opening book, no
        neural network, no Stockfish: every move it plays comes from the search described here.</>}
    >
      <Section id="overview" number={1} title="What Turk is">
        <p>
          A chess engine needs two things: a way to <strong>judge a position</strong> ("who is better here, and by how much?")
          and a way to <strong>search</strong> the moves ahead to find the one that leads to the best position it can force.
          Turk's search was built in steps, each one measured, from the textbook algorithm to the tricks real engines use.
        </p>
        <Stats items={[
          ['~10k', 'positions per second (pure Python)'],
          ['4–5', 'half-moves deep at level 4 (3 s)'],
          ['57%', 'fewer positions thanks to its cache'],
          ['6 / 6', 'wins vs Stockfish at 1320 Elo'],
        ]} />
        <p>
          The rules of chess (legal moves, check, mate) come from the <code>python-chess</code> library;
          the evaluation and all the searching are our own code in <code>engine/</code>.
        </p>
      </Section>

      <Section id="evaluation" number={2} title="Judging a position">
        <p>
          Turk's evaluation adds up five well-known ideas into one score in centipawns (100 = one pawn), positive when White is better:
        </p>
        <ul>
          <li><strong>Material</strong>: pawn 100, knight 320, bishop 330, rook 500, queen 900.</li>
          <li><strong>Piece placement</strong>: a bonus or penalty for each piece's square (the tables below).</li>
          <li><strong>Pawn structure</strong>: doubled and isolated pawns are weak, passed pawns are strong (more so the further they've advanced).</li>
          <li><strong>King safety</strong>: a bonus for pawns still sheltering the king.</li>
          <li><strong>Mobility</strong>: having more legal moves is usually good.</li>
        </ul>
        {tables && <PieceSquareTables data={tables} />}
        <p>
          The evaluation alone is short-sighted: it can't see that a piece is about to be captured. That is what the search is for.
          You can see this exact breakdown for any position in <a href="#lab" className="text-accent">Turk's lab</a> below.
        </p>
      </Section>

      <Section id="minimax" number={3} title="Minimax">
        <p>
          Turk looks at every move it could play, every reply, every reply to that, down to a fixed depth, and evaluates the positions at the bottom.
          Then it works back up: on its own turns it picks the <em>highest</em> score, on the opponent's turns it assumes the opponent picks the
          <em> lowest</em> (the best reply for them). That is <strong>minimax</strong>.
        </p>
        <MinimaxTree />
        <p>
          The catch is size. A chess position has about 30 legal moves, so every extra half-move multiplies the work by ~30:
          depth 4 means roughly a million positions. In pure Python that's minutes per move.
        </p>
      </Section>

      <Section id="alphabeta" number={4} title="Alpha-beta pruning">
        <p>
          Most of those positions don't matter. Once Turk has found a move that guarantees it a certain score (<em>alpha</em>), any
          opponent reply that already holds Turk below that score proves the whole branch is worse, so the rest of the branch is skipped.
          The same logic works for the opponent's guaranteed score (<em>beta</em>). Toggle the tree above to <strong>Alpha-beta</strong> to see it.
        </p>
        <Callout>
          Alpha-beta is <strong>exact</strong>: it always returns the same score as minimax, just with less work.
          Our tests check this on every test position (<code>engine/test_search.py</code>), and the lab below shows it live.
        </Callout>
        {bench ? <NodesChart bench={bench} /> : <p className="text-sm text-muted">(The node-count chart appears once <code>engine/benchmark.py</code> has been run.)</p>}
        <p>At depth 3 alpha-beta already cuts the work by 86–92% on our test positions, and the saving grows with depth.</p>
      </Section>

      <Section id="ordering" number={5} title="Move ordering">
        <p>
          Alpha-beta prunes the most when the best move is searched <em>first</em>, since it sets the strongest bound early.
          Turk tries moves in a smart order:
        </p>
        <ul>
          <li><strong>The best move from the previous search</strong> (from iterative deepening or the cache) goes first.</li>
          <li><strong>Captures</strong>, best first by MVV-LVA: "most valuable victim, least valuable attacker" (pawn takes queen before queen takes pawn).</li>
          <li><strong>Killer moves</strong>: quiet moves that caused a cut-off at the same depth elsewhere in the tree are likely good here too.</li>
        </ul>
        <p>This took another 19–62% off alpha-beta's node count on the test positions, with the same answers.</p>
      </Section>

      <Section id="quiescence" number={6} title="Quiescence search">
        <p>
          A search that stops at a fixed depth can be fooled by the <strong>horizon effect</strong>: if the last move it looks at is
          "I take a pawn", it never sees the reply "…and I take your bishop back". Quiescence search fixes this by continuing past the depth
          limit with <em>captures only</em>, until the position is quiet, before evaluating.
        </p>
        <Callout>
          In the "Horizon trap" position in the lab, plain alpha-beta at depth 1 grabs the pawn with Bxf7 (+2.59), not seeing the
          king recapture. With quiescence Turk sees the trade through and plays a quiet move instead.
        </Callout>
      </Section>

      <Section id="deepening" number={7} title="Iterative deepening & time">
        <p>
          In a real game Turk has a clock, not a depth. So it searches depth 1, then 2, then 3, …, and plays the move from the deepest
          search that finished. Each depth also gives the next one a great first move to try (see move ordering), so the shallow
          searches nearly pay for themselves.
        </p>
        <p><strong>Time management (new for the website).</strong> Two fixes after testing Turk in blitz:</p>
        <ul>
          <li>Turk used to check the time only between depths, so a depth started just before the deadline ran to the end, sometimes many times over budget. Now a search that runs out of time is <strong>abandoned mid-depth</strong> and the last finished depth's move is played.</li>
          <li>Turk now budgets from its <strong>own clock</strong>: about 1/30 of its remaining time plus the increment, never more than its level allows. Low on time, it plays faster, like a person.</li>
        </ul>
        {bench && <LevelsChart bench={bench} />}
      </Section>

      <Section id="tt" number={8} title="Transposition table">
        <p>
          The same position can be reached by different move orders (1.e4 e5 2.Nf3 and 1.Nf3 e5 2.e4). A <strong>transposition table</strong>
          remembers what Turk already worked out about each position, so it is looked up instead of searched again.
        </p>
        <p>
          Positions are keyed by <strong>Zobrist hashing</strong>: a random 64-bit number for every piece on every square (plus side to move,
          castling rights and en passant), XORed together. Each entry stores the depth searched, the score, whether that score is exact or
          only a bound (because of alpha-beta cut-offs), and the best move. In a 2-second search from the start position the table took
          Turk to the same depth with the same move using <strong>57% fewer positions</strong>. Turk keeps one table for the whole game.
        </p>
      </Section>

      <Section id="lab" number={9} title="Turk's lab (try it)">
        <p>
          Set up a position by moving pieces (for either side) or pick a preset, then: see Turk's evaluation split into its five parts,
          run all five searches on it side by side, or let Turk think and watch it go deeper. These call the real engine code.
        </p>
        <TurkLab />
      </Section>

      <Section id="strength" number={10} title="How strong is it?">
        <p>
          We played Turk against Stockfish set to its weakest calibrated level, <strong>1320 Elo</strong>
          (<code>engine/matches.py</code>). Stockfish judged Turk's moves with ACPL, the average centipawn loss also used by the Elo predictor.
        </p>
        <div className="card overflow-x-auto my-4">
          <table className="table">
            <thead><tr><th>Turk thinking time</th><th>Result vs Stockfish 1320</th><th className="text-right">Turk's ACPL</th></tr></thead>
            <tbody>
              <tr className="cursor-default"><td>0.3 s / move</td><td>3 wins, 0 draws, 0 losses</td><td className="text-right">54.8</td></tr>
              <tr className="cursor-default"><td>1.0 s / move</td><td>3 wins (2 in the series + 1 measured separately)</td><td className="text-right">14.2</td></tr>
            </tbody>
          </table>
        </div>
        <p>
          More thinking time gives much cleaner play (ACPL 55 → 14). Beating the 1320 floor only shows Turk is above it, so we then
          played a full ladder against Stockfish at 1320–2200 to put a number on each level: see{' '}
          <a href="#vs-stockfish" className="text-accent">Turk vs Stockfish</a> below. The ranges are still wide with a few games
          each, which is why the levels keep their thinking-time names. You can also <Link to="/play/turk" className="text-accent">play it yourself</Link> and
          let the <Link to="/how-elo" className="text-accent">Elo predictor</Link> rate both of you.
        </p>
        <Callout>
          <strong>Why the Elo predictor can misjudge Turk:</strong> it was trained on human-vs-human games where both players have similar
          ratings, so it partly judges you by how well your opponent played. Against an engine that isn't true, and Turk's steady clock use and
          opening choices look nothing like a human's. See <Link to="/how-elo#limits" className="text-accent">its limitations</Link>.
        </Callout>
      </Section>

      <Section id="vs-stockfish" number={11} title="Turk vs Stockfish: how accurate is it?">
        <VsStockfish />
        <p className="text-xs text-muted mt-8 opacity-70">Rumour has it Turk has a cabinet. Try typing its name.</p>
      </Section>
    </ExplainerLayout>
  )
}
