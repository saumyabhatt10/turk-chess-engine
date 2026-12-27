// Time controls are stored like lichess ("180+2": seconds + increment
// seconds), because that is what the Elo model was trained on, and shown
// like chess.com ("3 | 2": minutes | increment seconds).

export const PRESETS = ['60+0', '180+0', '180+2', '300+0', '600+0']

// The five time controls the Elo model was trained on.
export const TRAINED = new Set(PRESETS)

export function parse(tc: string) {
  const [base, increment] = tc.split('+').map(Number)
  return { base, increment }
}

export function label(tc: string) {
  const { base, increment } = parse(tc)
  const minutes = base / 60
  const shown = Number.isInteger(minutes) ? String(minutes) : minutes.toFixed(1)
  return `${shown} | ${increment}`
}

// Lichess's speed categories (same rule as elo/predictor.py speed_of).
export function speed(tc: string) {
  const { base, increment } = parse(tc)
  const estimated = base + 40 * increment
  if (estimated < 180) return 'Bullet'
  if (estimated < 480) return 'Blitz'
  return 'Rapid'
}

// Clock text: m:ss, with tenths under 20 seconds.
export function formatClock(ms: number) {
  const seconds = Math.max(0, ms) / 1000
  const minutes = Math.floor(seconds / 60)
  if (seconds < 20) {
    return `${minutes}:${(seconds % 60).toFixed(1).padStart(4, '0')}`
  }
  return `${minutes}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`
}
