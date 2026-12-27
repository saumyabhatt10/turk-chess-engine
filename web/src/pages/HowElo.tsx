import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { Callout, ExplainerLayout, Figure, SERIES, Section, Stats, axisTick, tooltipStyle } from '../components/Explainer'

// ============================================================
// Data: the CSVs in results/ (written by elo/train.py and
// elo/analysis.py), served by the Python server.
// ============================================================

type Row = Record<string, number | string>
interface Results {
  model_scores: Row[]
  feature_importance: Row[]
  error_by_band: Row[]
  learning_curve: Row[]
  ridge_coefficients: Row[]
  subset_buckets: Row[]
}

const SECTIONS = [
  { id: 'task', title: 'The task' },
  { id: 'data', title: 'The data' },
  { id: 'features', title: 'From moves to numbers' },
  { id: 'models', title: 'Five models compared' },
  { id: 'accuracy', title: 'How accurate is it?' },
  { id: 'inside', title: 'What the model looks at' },
  { id: 'live', title: 'Rating a game live' },
  { id: 'limits', title: 'Limitations' },
]

const MODEL_NAMES: Record<string, string> = {
  baseline_mean: 'Baseline (mean)', linear: 'Linear', ridge: 'Ridge',
  random_forest: 'Random forest', gradient_boosting: 'Gradient boosting',
}

const FEATURE_NAMES: Record<string, string> = {
  acpl_opening: 'Opening accuracy (ACPL)', opp_acpl: "Opponent's ACPL", time_control: 'Time control',
  acpl_middlegame: 'Middlegame ACPL', time_per_move: 'Time per move', time_first10: 'Time on first 10 moves',
  time_per_move_std: 'Time-use spread', capture_rate: 'Capture rate', eco_group: 'Opening family',
  moves: 'Game length', near_best_rate: 'Near-best moves', won_on_time: 'Won on time',
  clock_left_end: 'Clock left at end', check_rate: 'Check rate', acpl_endgame: 'Endgame ACPL',
  castled_move: 'When castled', blunder_rate: 'Blunders', lost_on_time: 'Lost on time',
  mistake_rate: 'Mistakes', score: 'Result', inaccuracy_rate: 'Inaccuracies',
  time_trouble_rate: 'Time trouble', is_white: 'Playing White',
}
const nice = (f: string) => FEATURE_NAMES[f] ?? f

// ============================================================
// Figures
// ============================================================

function BucketsChart({ rows }: { rows: Row[] }) {
  const bands = [...new Set(rows.map((r) => Number(r.rating_band)))].sort((a, b) => a - b)
  const tcs = [...new Set(rows.map((r) => String(r.time_control)))]
  const data = bands.map((band) => {
    const row: Row = { band }
    for (const tc of tcs) row[tc] = Number(rows.find((r) => Number(r.rating_band) === band && r.time_control === tc)?.games ?? 0)
    return row
  })
  return (
    <Figure title="Games kept per rating band" caption="Each (time control, 100-point band) bucket is capped at 5,000 games, so the model sees as many 900s as 2400s. Only the extremes, where few analysed games exist, fall short.">
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey="band" tick={axisTick} stroke="var(--line)" />
          <YAxis tick={axisTick} stroke="var(--line)" tickFormatter={(v) => `${v / 1000}k`} />
          <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(255,255,255,0.04)' }} labelFormatter={(b) => `Rating ${b}–${Number(b) + 99}`} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {tcs.map((tc, i) => <Bar key={tc} dataKey={tc} stackId="a" fill={SERIES[i % SERIES.length]} isAnimationActive={false} />)}
        </BarChart>
      </ResponsiveContainer>
    </Figure>
  )
}

function ModelsChart({ rows }: { rows: Row[] }) {
  const groups = ['all', 'bullet', 'blitz', 'rapid']
  const models = Object.keys(MODEL_NAMES)
  const data = groups.map((group) => {
    const row: Row = { group: group === 'all' ? 'All time controls' : group[0].toUpperCase() + group.slice(1) }
    for (const m of models) row[MODEL_NAMES[m]] = Math.round(Number(rows.find((r) => r.group === group && r.model === m)?.MAE ?? 0))
    return row
  })
  return (
    <Figure title="Average error (MAE, Elo points; lower is better)" caption="Test set: 206,802 player-games the models never saw. Gradient boosting wins in every group and roughly halves the baseline's error.">
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={data} margin={{ top: 5, right: 10, left: -5, bottom: 5 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey="group" tick={axisTick} stroke="var(--line)" />
          <YAxis tick={axisTick} stroke="var(--line)" />
          <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {models.map((m, i) => (
            <Bar key={m} dataKey={MODEL_NAMES[m]} fill={['#5a5650', '#6fa8dc', '#4f86b8', '#e0a84a', '#81b64c'][i]} radius={[3, 3, 0, 0]} isAnimationActive={false} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </Figure>
  )
}

function BandChart({ rows }: { rows: Row[] }) {
  const pick = (model: string) => rows.filter((r) => r.group === 'all' && r.model === model)
  const gb = pick('gradient_boosting'), base = pick('baseline_mean')
  const data = gb.map((r) => ({
    band: Number(r.rating_band),
    'Gradient boosting': Math.round(Number(r.mean)),
    'Baseline (mean)': Math.round(Number(base.find((b) => b.rating_band === r.rating_band)?.mean ?? 0)),
  }))
  return (
    <Figure title="Error by true rating (MAE, Elo)" caption="Most accurate in the middle (~250 Elo around 1400–2000), worst at the extremes. One game rarely proves an extreme rating, so predictions are pulled toward the middle (regression toward the mean).">
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data} margin={{ top: 5, right: 10, left: -5, bottom: 5 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey="band" tick={axisTick} stroke="var(--line)" />
          <YAxis tick={axisTick} stroke="var(--line)" />
          <Tooltip {...tooltipStyle} labelFormatter={(b) => `True rating ${b}–${Number(b) + 199}`} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Line dataKey="Gradient boosting" stroke="#81b64c" strokeWidth={2.5} dot={{ r: 3 }} isAnimationActive={false} />
          <Line dataKey="Baseline (mean)" stroke="#5a5650" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </Figure>
  )
}

function LearningCurve({ rows }: { rows: Row[] }) {
  const data = rows.map((r) => ({ rows: Number(r.train_rows), MAE: Number(r.MAE) }))
  return (
    <Figure title="Learning curve" caption="Error vs number of training rows (log scale). Going from 300k to 827k rows gains only ~2 Elo: more games of the same kind barely help. The limit is how much one game reveals about a player.">
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 5, right: 15, left: -5, bottom: 5 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey="rows" scale="log" domain={['dataMin', 'dataMax']} type="number" tick={axisTick} stroke="var(--line)"
            tickFormatter={(v) => `${Math.round(v / 1000)}k`} ticks={data.map((d) => d.rows)} />
          <YAxis domain={['dataMin - 5', 'dataMax + 5']} tick={axisTick} stroke="var(--line)" tickFormatter={(v) => String(Math.round(v))} />
          <Tooltip {...tooltipStyle} labelFormatter={(v) => `${Number(v).toLocaleString()} rows`} formatter={(v) => [Number(v).toFixed(1), 'MAE']} />
          <Line dataKey="MAE" stroke="#81b64c" strokeWidth={2.5} dot={{ r: 4 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </Figure>
  )
}

function ImportanceChart({ rows }: { rows: Row[] }) {
  const data = rows.slice(0, 12).map((r) => ({ feature: nice(String(r.feature)), value: Number(r['importance_%']) }))
  return (
    <Figure title="Feature importance (gradient boosting, % of total gain)" caption="How much each input reduced the prediction error across all 800 trees. Opening accuracy dominates; the opponent's play is second.">
      <ResponsiveContainer width="100%" height={340}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 20, left: 20, bottom: 0 }}>
          <XAxis type="number" tick={axisTick} stroke="var(--line)" unit="%" />
          <YAxis type="category" dataKey="feature" tick={axisTick} stroke="var(--line)" width={160} />
          <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(255,255,255,0.04)' }} formatter={(v) => [`${v}%`, 'importance']} />
          <Bar dataKey="value" fill="#81b64c" radius={[0, 4, 4, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </Figure>
  )
}

function RidgeChart({ rows }: { rows: Row[] }) {
  const data = rows.slice(0, 12).map((r) => ({ feature: nice(String(r.feature)), value: Number(r.elo_per_sd) }))
  return (
    <Figure title="Linear view: Elo change per +1 standard deviation (ridge regression)" caption="Green = goes with higher ratings, red = lower. Spending more time per move goes with lower ratings, but spending it unevenly (fast routine moves, long thinks at critical moments) goes with higher ones. Read correlated features together.">
      <ResponsiveContainer width="100%" height={340}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 20, left: 20, bottom: 0 }}>
          <XAxis type="number" tick={axisTick} stroke="var(--line)" />
          <YAxis type="category" dataKey="feature" tick={axisTick} stroke="var(--line)" width={160} />
          <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(255,255,255,0.04)' }} formatter={(v) => [`${v} Elo`, 'per +1 SD']} />
          <Bar dataKey="value" isAnimationActive={false}>
            {data.map((d) => <Cell key={d.feature} fill={d.value >= 0 ? '#8fcf63' : '#e8705f'} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Figure>
  )
}

// ============================================================
// Page
// ============================================================

export default function HowElo() {
  const [results, setResults] = useState<Results | null>(null)
  useEffect(() => { fetch('/api/results/elo').then((r) => r.json()).then(setResults).catch(() => {}) }, [])

  const gb = results?.model_scores.find((r) => r.group === 'all' && r.model === 'gradient_boosting')

  return (
    <ExplainerLayout
      title="How the Elo predictor works"
      sections={SECTIONS}
      intro={<>Give the model one game of chess and it estimates each player's rating from <em>how they played</em>:
        how accurate their moves were, what kind of mistakes they made, and how they used their clock.
        It's a regression model trained on half a million rated lichess games.</>}
    >
      <Section id="task" number={1} title="The task">
        <p>
          Predict a player's lichess rating (Elo) from a single game. The answer is a number, so this is <strong>regression</strong>.
          The opponent's rating is deliberately <em>not</em> an input: lichess pairs players of similar strength, so it would
          almost give the answer away, and it doesn't exist when you play our engine.
        </p>
        <Stats items={[
          ['89.3M', 'games in the July 2026 lichess database'],
          ['517k', 'games used (1.03M player rows)'],
          [gb ? `±${Math.round(Number(gb.MAE))}` : '±278', 'Elo average error'],
          [gb ? Number(gb.R2).toFixed(2) : '0.67', 'R² (share of rating variation explained)'],
        ]} />
      </Section>

      <Section id="data" number={2} title="The data">
        <p>
          The source is the official <strong>lichess open database</strong> for July 2026: every rated game played that month,
          a 29 GB compressed file. About 10% of games have been analysed by lichess's Stockfish, which tags every move with an
          evaluation (<code>[%eval 0.35]</code>) and the clock time (<code>[%clk 0:04:58]</code>). Those are the games we need,
          because move quality is the heart of the model.
        </p>
        <p>A single pass over the file keeps a game only if it:</p>
        <ul>
          <li>uses one of the 5 most played time controls (1|0, 3|0, 3|2, 5|0, 10|0: 79.5% of all games),</li>
          <li>ended normally or on time (no abandoned games), with a real result,</li>
          <li>has engine evaluations, and is at least 20 half-moves long.</li>
        </ul>
        <p>
          Ratings on lichess form a bell curve. Trained on that, a model learns that "about 1650" is usually close and never dares predict
          900 or 2500. So the subset is <strong>rating-balanced</strong>:
        </p>
        {results && results.subset_buckets.length > 0 && <BucketsChart rows={results.subset_buckets} />}
      </Section>

      <Section id="features" number={3} title="From moves to numbers">
        <p>
          Each game becomes <strong>two rows</strong>, one per player, each describing how that player played. The key measurement is
          <strong> centipawn loss</strong>: how much worse the engine's evaluation got, for the player who moved, after each move
          (1 pawn = 100 centipawns). A perfect move loses 0; dropping a piece loses 300+.
        </p>
        <div className="grid gap-3 sm:grid-cols-2 my-5 not-prose">
          {[
            ['Move quality', 'Average centipawn loss (ACPL) in the opening, middlegame and endgame; share of near-best moves; rates of inaccuracies, mistakes and blunders (lichess\'s own thresholds).'],
            ['Clock use', 'Time per move and how uneven it is, time spent on the first 10 moves, how often in time trouble, clock left at the end. All as fractions of the time available, so 1-minute and 10-minute games compare.'],
            ['Style', 'Share of captures and checks, when (or whether) the player castled, game length.'],
            ['Context', 'Time control, opening family, playing White or Black, the result, whether it ended on time, and how well the opponent played (their ACPL, not their rating).'],
          ].map(([title, text]) => (
            <div key={title} className="card">
              <div className="font-semibold text-accent">{title}</div>
              <p className="text-sm text-muted mt-1 leading-relaxed">{text}</p>
            </div>
          ))}
        </div>
        <p>
          We also compute lichess's <strong>accuracy %</strong>, which turns evaluations into winning chances first, so losing a pawn when
          already 10 pawns up doesn't count as a disaster. Features that measured the same thing twice (for example ACPL and accuracy,
          r = 0.88) were removed, leaving <strong>21 numeric + 2 category features</strong>. That cost only 4 Elo of accuracy but made every
          part of the model explainable.
        </p>
      </Section>

      <Section id="models" number={4} title="Five models compared">
        <p>From simplest to strongest; all trained on the same 80% of games and tested on the other 20% (both rows of a game always on the same side):</p>
        <ul>
          <li><strong>Baseline</strong>: always guess the average rating. The floor every model must beat.</li>
          <li><strong>Linear and ridge regression</strong>: a weighted sum of the features. Easy to read.</li>
          <li><strong>Random forest</strong>: 300 independent decision trees, averaged.</li>
          <li><strong>Gradient boosting</strong> (XGBoost): 800 trees built one after another, each correcting the errors of the trees before it.</li>
        </ul>
        <p>Each model is trained once on all time controls together and once per speed (bullet, blitz, rapid), since lichess keeps a separate rating for each.</p>
        {results && <ModelsChart rows={results.model_scores} />}
        <p>
          The tree models win because the relationship isn't a straight line: losing 50 centipawns a move separates a 900 from a 1500 far more
          than a 2200 from a 2600, and features interact (time use matters differently depending on move quality). Slower games are easier
          to predict (rapid 257 vs bullet 296 Elo error): with more time, moves reflect skill more than speed and luck.
        </p>
      </Section>

      <Section id="accuracy" number={5} title="How accurate is it?">
        {results && <BandChart rows={results.error_by_band} />}
        {results && <LearningCurve rows={results.learning_curve} />}
        <Callout>
          The flat learning curve says the remaining error isn't for lack of data: a single game is simply a small sample of how
          someone plays. Rating several games of the same player and averaging would be the way to get closer.
        </Callout>
      </Section>

      <Section id="inside" number={6} title="What the model looks at">
        {results && <ImportanceChart rows={results.feature_importance} />}
        <p>
          <strong>How accurately you play the first 10 moves</strong> is by far the strongest signal: stronger players know their openings
          and rarely lose anything early. The opponent's play comes second (more on why in <a href="#limits" className="text-accent">limitations</a>),
          and clock-use features together carry about 17%.
        </p>
        {results && <RidgeChart rows={results.ridge_coefficients} />}
      </Section>

      <Section id="live" number={7} title="Rating a game live">
        <p>When you <Link to="/play/friend" className="text-accent">play on this site</Link>, every move goes through the same pipeline as the training data:</p>
        <ol className="list-decimal pl-5 space-y-1 text-[#cfcac2]">
          <li>Stockfish 19 (running in your browser) evaluates the new position at depth 16, like lichess's <code>[%eval]</code>.</li>
          <li>The move gets lichess's mark (<code>?!</code> <code>?</code> <code>??</code>) from the drop in winning chances: our rule matches lichess's own marks on 92% of moves.</li>
          <li>The exact same feature code used for training (<code>features.player_rows</code>) describes both players so far.</li>
          <li>The gradient-boosting model for the game's speed predicts both ratings.</li>
        </ol>
        <p>
          <strong>"Why these numbers?"</strong> Every estimate comes with a breakdown: XGBoost can split each prediction into exact contributions
          from each feature (SHAP values) that add up to the final number. So the site can say, for example, "your opening accuracy added
          +210, your clock use took away −80".
        </p>
        <p>We checked the live pipeline against a real lichess game: our own Stockfish evals gave ACPL 42 vs lichess's 43 and estimates within ~25 Elo.</p>
      </Section>

      <Section id="limits" number={8} title="Limitations">
        <ul>
          <li><strong>One game is little evidence.</strong> Average error is ~280 Elo; short games (under 20 half-moves) are marked as early estimates.</li>
          <li><strong>Extremes are pulled to the middle.</strong> Very strong and very weak players are under- and over-estimated (regression toward the mean).</li>
          <li>
            <strong>Human vs engine games are outside the training data.</strong> In training, both players always have similar ratings, so
            "your opponent played well" really does mean "you're probably strong too". Against Turk that isn't true: Turk's accurate moves push
            <em> your</em> estimate up and your mistakes push <em>Turk's</em> down. Turk's clock use (steady thinking, no instant opening moves)
            also looks nothing like a human's. This is the most likely reason one blitz game that Turk won still rated the human ~1750 and Turk ~1125.
          </li>
          <li><strong>Opening family is unknown</strong> for games played here (we don't look up ECO codes), which costs a little (~3% of importance).</li>
          <li><strong>Only lichess, only one month.</strong> chess.com ratings run on a different scale.</li>
        </ul>
        <Callout>
          Try it on your own games: paste any lichess or chess.com PGN into the <Link to="/elo" className="text-accent">Elo predictor</Link>.
          Games with clock times give the best estimate.
        </Callout>
      </Section>
    </ExplainerLayout>
  )
}
