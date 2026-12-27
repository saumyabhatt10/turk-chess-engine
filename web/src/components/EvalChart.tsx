import { Area, AreaChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

// Stockfish's evaluation after every half-move (White's view, pawns),
// like lichess's analysis graph. Click a point to jump to that move.
export function EvalChart({ evals, current, onSelect, height = 120 }: {
  evals: (number | null)[]; current?: number; onSelect?: (ply: number) => void; height?: number
}) {
  const data = evals.map((cp, ply) => ({ ply, pawns: cp === null ? null : Math.max(-6, Math.min(6, cp / 100)) }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ top: 4, right: 0, bottom: 0, left: 0 }}
        onClick={(state) => { const i = Number(state?.activeIndex); if (!Number.isNaN(i)) onSelect?.(i) }}>
        <defs>
          <linearGradient id="evalFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="50%" stopColor="#f1efe9" stopOpacity={0.9} />
            <stop offset="50%" stopColor="#f1efe9" stopOpacity={0.9} />
          </linearGradient>
        </defs>
        <XAxis dataKey="ply" hide />
        <YAxis domain={[-6, 6]} hide />
        <ReferenceLine y={0} stroke="var(--muted)" strokeDasharray="3 3" />
        {current !== undefined && current >= 0 && <ReferenceLine x={current} stroke="var(--accent)" />}
        <Tooltip
          contentStyle={{ background: 'var(--panel-2)', border: '1px solid var(--line)', borderRadius: 8 }}
          labelFormatter={(ply) => `Move ${Math.floor(Number(ply) / 2) + 1}${Number(ply) % 2 ? '…' : '.'}`}
          formatter={(v) => [Number(v).toFixed(2), 'Eval']}
        />
        <Area type="monotone" dataKey="pawns" stroke="#d8d4cc" fill="url(#evalFill)" baseValue={-6}
          isAnimationActive={false} connectNulls />
      </AreaChart>
    </ResponsiveContainer>
  )
}
