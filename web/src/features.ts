import {other, PASS, type Game} from './game.ts'
import {replay, type LocalState} from './rules.ts'
import type {Leaf} from './lead.ts'

interface Encoder {
  memory: WebAssembly.Memory
  _initialize(): void
  moves(): number
  encode(count: number, candidates: number): number
}

const spatial = PASS * 22
const width = spatial + 19

export async function loadEncoder(bytes: ArrayBuffer) {
  function unavailable(): never { throw Error('The search encoder stopped.') }
  const {instance} = await WebAssembly.instantiate(bytes, {
    wasi_snapshot_preview1: {
      proc_exit: unavailable, fd_write: unavailable, fd_read: unavailable, fd_seek: unavailable, fd_close: unavailable,
      environ_get: () => 0,
      environ_sizes_get(count: number, size: number) {
        const view = new DataView(wasm.memory.buffer)
        view.setUint32(count, 0, true)
        view.setUint32(size, 0, true)
        return 0
      },
    },
  })
  const wasm = instance.exports as unknown as Encoder
  wasm._initialize()
  const buffer = new Int32Array(wasm.memory.buffer, wasm.moves(), 808)

  return (game: Game, state: LocalState, actions: number[]): Leaf[] => {
    if (state.status !== 'playing' || state.frame.turn === game.human || actions.length < 1 ||
        actions.length > 8 || new Set(actions).size !== actions.length ||
        actions.some(a => !Number.isInteger(a) || !state.legal[a])) throw Error('Invalid search moves.')

    // A certified ending has an exact lead. For an unresolved second pass evaluate the root.
    const candidates: number[] = []
    const indices = actions.map(action => {
      if (action === PASS && game.moves.at(-1) === PASS) {
        const end = replay({...game, moves: [...game.moves, PASS]})
        const points = end.outcome?.white_minus_black_halfpoints
        if (points != null) return {whiteLead: points / 2}
        action = -1
      }
      return candidates.push(action) - 1
    })
    buffer.set(game.moves)
    buffer.set(candidates, game.moves.length)
    const offset = candidates.length ? wasm.encode(game.moves.length, candidates.length) : 0
    if (candidates.length && !offset) throw Error('Unable to encode search moves.')
    return indices.map(index => {
      if (typeof index !== 'number') return index
      const row = new Float32Array(wasm.memory.buffer, offset + index * width * 4, width)
      return {
        turn: candidates[index] === -1 ? state.frame.turn : other(state.frame.turn),
        spatial: row.slice(0, spatial), globals: Array.from(row.subarray(spatial)),
      }
    })
  }
}
