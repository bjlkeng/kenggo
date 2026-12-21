import {other, PASS, type Color, type Frame} from './game.ts'

export type Owner = Color | 'neutral'
export type Marks = {dead: number[], owners: Record<number, Owner>}
export type SavedMarks = Marks | {dead: number[], neutral: number[]}
export const unmarked: Marks = {dead: [], owners: {}}

function neighbors(p: number) {
  return [p - 19, p + 19, p % 19 ? p - 1 : -1, p % 19 < 18 ? p + 1 : -1]
    .filter(n => n >= 0 && n < PASS)
}

function group(board: string, point: number) {
  const points = new Set([point])
  for (const p of points) {
    for (const n of neighbors(p)) if (board[n] === board[p]) points.add(n)
  }
  return Array.from(points)
}

function cleared(board: string, dead: number[]) {
  const cells = Array.from(board)
  for (const p of dead) cells[p] = '.'
  return cells.join('')
}

function surroundedBy(board: string, region: number[]): Color | undefined {
  const edges = new Set(region.flatMap(neighbors).map(n => board[n]))
  edges.delete('.')
  if (edges.size === 1) return Array.from(edges)[0] as Color
}

export function suggest(board: string): Marks {
  const dead: number[] = []
  for (let p = 0; p < PASS; p++) {
    const stone = board[p]
    if (stone === '.') continue
    const adjacent = neighbors(p)
    if (adjacent.some(n => board[n] === stone)) continue
    const enemy = other(stone as Color)
    const liberties = adjacent.filter(n => board[n] === '.')
    if (!liberties.length || liberties.length > 2) continue
    if (liberties.some(q => neighbors(q).filter(n => board[n] === enemy).length < 2)) continue

    // Leave shared liberties and possible captures for the player to settle.
    const guards = new Set([p, ...liberties].flatMap(neighbors).filter(n => board[n] === enemy))
    const supported = Array.from(guards).every(q => group(board, q).some(s =>
      neighbors(s).some(n => board[n] === '.' && !liberties.includes(n))))
    if (!supported) continue
    const open = cleared(board, [p])
    const region = group(open, p)
    if (surroundedBy(open, region) !== enemy) continue
    if (region.some(n => n < 19) && region.some(n => n >= PASS - 19)) continue
    if (region.some(n => n % 19 === 0) && region.some(n => n % 19 === 18)) continue
    dead.push(p)
  }
  return {dead, owners: {}}
}

export function regionAt(board: string, marks: Marks, point: number) {
  return group(cleared(board, marks.dead), point)
}

function assign(marks: Marks, region: number[], owner: Owner | 'auto'): Marks {
  const owners = {...marks.owners}
  for (const p of region) {
    if (owner === 'auto') delete owners[p]
    else owners[p] = owner
  }
  return {...marks, owners}
}

export function mark(board: string, marks: Marks, point: number, owner?: Owner | 'auto'): Marks {
  if (board[point] === '.') {
    const choice = owner ?? (marks.owners[point] === 'neutral' ? 'auto' : 'neutral')
    return assign(marks, regionAt(board, marks, point), choice)
  }
  const chain = group(board, point)
  const restoring = marks.dead.includes(point)
  const dead = restoring ? marks.dead.filter(n => !chain.includes(n)) : marks.dead.concat(chain)
  const next = {...marks, dead}
  // Only the region that splits or merges loses its manual assignment.
  return assign(next, regionAt(board, restoring ? marks : next, point), 'auto')
}

export function count(frame: Frame, saved?: SavedMarks) {
  const marks: Marks = !saved ? suggest(frame.board) : 'owners' in saved ? saved
    : {dead: saved.dead, owners: Object.fromEntries(saved.neutral.map(p => [p, 'neutral']))}
  const board = cleared(frame.board, marks.dead)
  const score = {B: frame.captures.B, W: frame.captures.W + 6.5}
  for (const p of marks.dead) score[other(frame.board[p] as Color)]++
  const territory: Record<number, Color> = {}
  const visited = new Set<number>()
  for (let p = 0; p < PASS; p++) {
    if (board[p] !== '.' || visited.has(p)) continue
    const region = group(board, p)
    region.forEach(x => visited.add(x))
    const color = marks.owners[p] ?? surroundedBy(board, region)
    if (!color || color === 'neutral') continue
    score[color] += region.length
    for (const q of region) territory[q] = color
  }
  const leader: Color = score.B > score.W ? 'B' : 'W'
  return {score, territory, marks, leader, margin: Math.abs(score.B - score.W)}
}
