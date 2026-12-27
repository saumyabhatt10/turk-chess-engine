import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

// Both players' estimated ratings after every half-move.
export function EloChart({ history, height = 150 }: { history: [number, number, number][]; height?: number }) {
  const data = history.map(([ply, white, black]) => ({ ply, white, black }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
        <CartesianGrid stroke="var(--line)" vertical={false} />
        <XAxis dataKey="ply" tick={{ fill: 'var(--muted)', fontSize: 11 }} stroke="var(--line)"
          tickFormatter={(ply) => String(Math.ceil(ply / 2))} />
        <YAxis domain={['dataMin - 100', 'dataMax + 100']} tick={{ fill: 'var(--muted)', fontSize: 11 }}
          stroke="var(--line)" tickFormatter={(v) => String(Math.round(v / 50) * 50)} />
        <Tooltip
          contentStyle={{ background: 'var(--panel-2)', border: '1px solid var(--line)', borderRadius: 8 }}
          labelStyle={{ color: 'var(--muted)' }}
          labelFormatter={(ply) => `Move ${Math.ceil(Number(ply) / 2)}`}
        />
        <Line type="monotone" dataKey="white" name="White" stroke="var(--white-line)" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line type="monotone" dataKey="black" name="Black" stroke="var(--accent)" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}
