import {createStore, get, update, values} from 'idb-keyval'
import {bestLead, choose, result, type Color, type Game, type Settings} from './game.ts'
import {replay, type LocalState} from './rules.ts'
import {officialRankResult} from './rank.ts'
import {resolveProfile} from './persona.ts'
import {exportSgf} from './sgf.ts'
import {assets, saveFile, type Assets} from './assets.ts'
import PolicyWorker from './policy.worker.ts?worker&inline'
import {count, type SavedMarks} from './count.ts'

const store = createStore('kenggo', 'games')
export interface Saved {
  id: string
  updated: number
  rev: number
  game: Game
  board: string
  summary: string
  marks?: SavedMarks
  rankResult?: {winner: Color, source: 'official' | 'manual', margin?: number} | null
}
export interface Match {
  saved: Saved
  state: LocalState
}

export const history = () => values<Saved>(store).then(xs => xs.sort((a, b) => b.updated - a.updated))
export function forget(target: Saved | Saved[]) {
  const all = Array.isArray(target)
  const expected = new Map((all ? target : [target]).map(g => [g.id, g.rev]))
  return store('readwrite', games => new Promise<void>((resolve, reject) => {
    const req = games.getAll(all ? undefined : target.id)
    req.onsuccess = () => {
      const current: Saved[] = req.result
      if (current.length !== expected.size || current.some(g => expected.get(g.id) !== g.rev)) {
        reject(Error('History changed in another tab. Nothing was deleted. Check the updated list and try again.'))
      } else if (all) games.clear()
      else games.delete(target.id)
    }
    games.transaction.oncomplete = () => resolve()
    games.transaction.onabort = () => reject(Error('Unable to delete saved games.'))
  }))
}

async function save(id: string, rev: number, game: Game, state: LocalState, include = true,
                    marks?: SavedMarks, updated = Date.now()) {
  const scoring = state.status === 'unresolved' ? count(state.frame, marks) : undefined
  const saved: Saved = {
    id, rev: rev + 1, game, updated, board: state.frame.board, summary: result(state),
    marks: scoring?.marks,
    rankResult: game.persona ? null : scoring && include
      ? {winner: scoring.leader, margin: scoring.margin, source: 'manual'}
      : officialRankResult(state, include),
  }
  await update<Saved>(id, old => {
    if (old?.rev !== (rev || undefined)) throw Error('Game changed in another tab. Reload to continue.')
    return saved
  }, store)
  return {state, saved}
}

export function saveRank({saved, state}: Match, include: boolean, marks?: SavedMarks) {
  return save(saved.id, saved.rev, saved.game, state, include, marks ?? saved.marks, marks ? Date.now() : saved.updated)
}

export function setHistoryRank(saved: Saved, include: boolean) {
  return saveRank({saved, state: replay(saved.game)}, include)
}

export async function start(settings: Settings, first?: number) {
  const game: Game = {
    ...settings, version: assets.profiles?.joint ? 'joint-output-v1' : 'scratch-93756-v1',
    seed: crypto.getRandomValues(new Uint32Array(1))[0],
    moves: first === undefined ? [] : [first], resigned: false,
  }
  resolveProfile(assets.profiles, game)
  return save(crypto.randomUUID(), 0, game, replay(game))
}

export async function resume(id: string): Promise<Match> {
  const saved = await get<Saved>(id, store)
  if (!saved) throw Error('This game is not in this browser’s history.')
  resolveProfile(assets.profiles, saved.game)
  return {saved, state: replay(saved.game)}
}

export async function play({saved}: Match, action: number | 'resign' | 'undo') {
  const game = {...saved.game}
  if (action === 'undo') game.moves = game.moves.slice(0, -2)
  else if (action === 'resign') game.resigned = true
  else game.moves = [...game.moves, action]
  return save(saved.id, saved.rev, game, replay(game))
}

export async function download(game: Game) {
  resolveProfile(assets.profiles, game)
  const sgf = await exportSgf(game, replay(game), assets.policy, assets.lead, assets.profiles)
  saveFile(new Blob([sgf], {type: 'application/x-go-sgf'}), 'KengGo-' + game.rank + '-' + game.seed + '.sgf')
}

const worker = new PolicyWorker()
let sequence = 0

interface Outputs {renderer: string, logits: number[], leads: number[]}

function infer<K extends keyof Outputs>(field: K, data?: {game: Game, actions?: number[]} | {assets: Assets}) {
  return new Promise<Outputs[K]>((resolve, reject) => {
    const id = ++sequence
    const timer = setTimeout(() => fail('GPU timed out. Reload to try again.'), 90000)
    function cleanup() {
      clearTimeout(timer)
      worker.removeEventListener('message', receive)
      worker.removeEventListener('error', failed)
    }
    function fail(message: string) {
      cleanup()
      reject(Error(message))
    }
    function receive({data}: MessageEvent) {
      if (data.id !== id) return
      cleanup()
      if (data.error) reject(Error(data.error))
      else resolve(data[field])
    }
    function failed() {
      fail('Could not run WebGL. Try a browser with GPU acceleration enabled.')
    }
    worker.addEventListener('message', receive)
    worker.addEventListener('error', failed)
    worker.postMessage({id, ...data})
  })
}

export function ready() {
  const renderer = infer('renderer', {assets})
  assets.policy.data = assets.lead.data = assets.features.data = ''
  return renderer
}

export async function reply({state, saved: {game}}: Match) {
  const choice = choose(await infer('logits', {game}), game)
  const move = Array.isArray(choice)
    ? bestLead(state.frame.turn, choice, await infer('leads', {game, actions: choice}))
    : choice
  if (!state.legal[move]) throw Error('Invalid model move.')
  return move
}
