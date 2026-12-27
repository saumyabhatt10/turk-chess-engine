import { Chessground } from 'chessground'
import type { Api } from 'chessground/api'
import type { Config } from 'chessground/config'
import type { DrawShape } from 'chessground/draw'
import type { Color, Dests, Key } from 'chessground/types'
import { forwardRef, useEffect, useImperativeHandle, useRef } from 'react'

// The chessboard. A thin React wrapper around chessground, the board
// lichess uses: drag-and-drop, click-to-move, premoves and animations
// all come from it.

export interface BoardHandle {
  playPremove: () => boolean
  cancelPremove: () => void
}

interface Props {
  fen: string
  orientation: Color
  turnColor: Color
  /** Who may move pieces: a colour, 'both' (2 players on one screen), or nobody. */
  movableColor?: Color | 'both'
  dests?: Dests
  lastMove?: Key[]
  check?: boolean
  premoves?: boolean
  viewOnly?: boolean
  /** Arrows/circles drawn by the page (e.g. Turk's chosen move). */
  autoShapes?: DrawShape[]
  /** Change this to put the pieces back to `fen` (e.g. after a wrong try). */
  resetKey?: number
  onMove?: (from: Key, to: Key) => void
  onPremoveSet?: () => void
  onPremoveUnset?: () => void
}

export const Board = forwardRef<BoardHandle, Props>(function Board(props, ref) {
  const element = useRef<HTMLDivElement>(null)
  const api = useRef<Api | null>(null)
  // The latest callbacks, so chessground never calls an outdated one.
  const callbacks = useRef(props)
  callbacks.current = props

  const config: Config = {
    fen: props.fen,
    orientation: props.orientation,
    turnColor: props.turnColor,
    lastMove: props.lastMove,
    check: props.check,
    coordinates: true,
    animation: { enabled: true, duration: 180 },
    highlight: { lastMove: true, check: true },
    movable: {
      free: false,
      // "View only" just means nobody may move. (chessground's own viewOnly
      // option can't be switched off later: a board created with it never
      // listens to the mouse, which the game review's "Retry" needs.)
      color: props.viewOnly ? undefined : props.movableColor,
      dests: props.dests ?? new Map(),
      showDests: true,
      events: { after: (from, to) => callbacks.current.onMove?.(from, to) },
    },
    premovable: {
      enabled: !!props.premoves,
      showDests: true,
      events: {
        set: () => callbacks.current.onPremoveSet?.(),
        unset: () => callbacks.current.onPremoveUnset?.(),
      },
    },
    draggable: { enabled: !props.viewOnly, showGhost: true },
    selectable: { enabled: !props.viewOnly },
    drawable: { enabled: true, autoShapes: props.autoShapes ?? [] },
  }

  useEffect(() => {
    if (!element.current) return
    api.current = Chessground(element.current, config)
    return () => api.current?.destroy()
    // Created once; later changes go through api.set below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Only when something about the position changes: re-applying the
  // same position mid-drag would drop the piece the user is holding.
  useEffect(() => {
    api.current?.set(config)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.fen, props.orientation, props.turnColor, props.movableColor, props.dests,
      props.lastMove?.join(), props.check, props.premoves, props.viewOnly,
      JSON.stringify(props.autoShapes ?? []), props.resetKey])

  useImperativeHandle(ref, () => ({
    playPremove: () => api.current?.playPremove() ?? false,
    cancelPremove: () => api.current?.cancelPremove(),
  }))

  return (
    <div className="board-frame">
      <div ref={element} className="board-inner" />
    </div>
  )
})
