import type { Reason } from '../lib/api'

// "Why this rating": the inputs that pushed one player's estimate up or
// down the most, in Elo points (XGBoost's SHAP contributions).
export function Reasons({ reasons, average }: { reasons: Reason[]; average?: number }) {
  const biggest = Math.max(1, ...reasons.map((r) => Math.abs(r.points)))
  return (
    <div className="space-y-1.5">
      {average !== undefined && (
        <p className="text-xs text-muted">Starts from the model's average ({average}), then:</p>
      )}
      {reasons.map((r) => (
        <div key={r.feature} className="reason">
          <span className="truncate">{r.label}</span>
          <div className="reason-track">
            <div className={`reason-bar ${r.points >= 0 ? 'up' : 'down'}`}
              style={{ width: `${(Math.abs(r.points) / biggest) * 50}%` }} />
          </div>
          <span className={`tabular-nums text-right ${r.points >= 0 ? 'text-good' : 'text-bad'}`}>
            {r.points >= 0 ? '+' : ''}{r.points}
          </span>
        </div>
      ))}
    </div>
  )
}
