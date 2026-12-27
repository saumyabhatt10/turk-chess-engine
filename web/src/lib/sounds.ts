// Game sounds. The files in public/sounds/ are lichess's "standard" set
// (AGPLv3+, see public/sounds/README.txt). Optional extra files --
// Check.mp3, Castle.mp3, Promote.mp3, Premove.mp3, GameEnd.mp3 -- are
// used if you add them; otherwise the closest standard sound plays.

export type Sound = 'move' | 'capture' | 'check' | 'castle' | 'promote' | 'premove'
  | 'illegal' | 'start' | 'end' | 'lowTime'

const FILES: Record<Sound, string[]> = {
  move: ['Move'],
  capture: ['Capture'],
  check: ['Check', 'Move'],
  castle: ['Castle', 'Move'],
  promote: ['Promote', 'Move'],
  premove: ['Premove', 'Select'],
  illegal: ['Error'],
  start: ['GenericNotify'],
  end: ['GameEnd', 'GenericNotify'],
  lowTime: ['LowTime'],
}

const cache = new Map<string, Promise<HTMLAudioElement | null>>()

function load(name: string) {
  if (!cache.has(name)) {
    cache.set(name, new Promise((resolve) => {
      const audio = new Audio(`/sounds/${name}.mp3`)
      audio.preload = 'auto'
      audio.addEventListener('canplaythrough', () => resolve(audio), { once: true })
      audio.addEventListener('error', () => resolve(null), { once: true })
      audio.load()
    }))
  }
  return cache.get(name)!
}

let enabled = true
export function setSoundEnabled(on: boolean) { enabled = on }

export async function play(sound: Sound) {
  if (!enabled) return
  for (const name of FILES[sound]) {
    const audio = await load(name)
    if (audio) {
      const copy = audio.cloneNode() as HTMLAudioElement // lets sounds overlap
      copy.volume = 0.8
      copy.play().catch(() => { /* the browser blocked it */ })
      return
    }
  }
}

export function preloadSounds() {
  Object.values(FILES).flat().forEach((name) => { void load(name) })
}
