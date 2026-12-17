import {other, PASS, type Color, type Frame} from './game.ts'

export const unmarked = {dead: [] as number[], neutral: [] as number[]}
export type Marks = typeof unmarked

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

function cleared(board: string, marks: Marks) {
  const cells = Array.from(board)
  for (const p of marks.dead) cells[p] = '.'
  return cells.join('')
}

export function mark(board: string, marks: Marks, point: number) {
  function toggle(list: number[], points: number[]) {
    return list.includes(point) ? list.filter(p => !points.includes(p)) : list.concat(points)
  }
  if (board[point] !== '.') return {dead: toggle(marks.dead, group(board, point)), neutral: []}
  return {...marks, neutral: toggle(marks.neutral, group(cleared(board, marks), point))}
}

export function count(frame: Frame, marks: Marks) {
  const board = cleared(frame.board, marks)
  const score = {B: frame.captures.B, W: frame.captures.W + 6.5}
  for (const p of marks.dead) score[other(frame.board[p] as Color)]++
  const territory: Record<number, Color> = {}
  const visited = new Set<number>()
  for (let p = 0; p < PASS; p++) {
    if (board[p] !== '.' || visited.has(p)) continue
    const region = group(board, p)
    region.forEach(x => visited.add(x))
    if (marks.neutral.includes(p)) continue
    const edges = new Set(region.flatMap(neighbors).map(n => board[n]))
    edges.delete('.')
    if (edges.size !== 1) continue
    const color = Array.from(edges)[0] as Color
    score[color] += region.length
    for (const q of region) territory[q] = color
  }
  return {score, territory}
}
