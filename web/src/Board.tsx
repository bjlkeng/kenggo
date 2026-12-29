import {memo, useState, type KeyboardEvent, type MouseEvent} from 'react'
import {Check, Hash, X} from 'lucide-react'
import {letters, notation, type Color, type Frame} from './game.ts'
import type {Marks} from './count.ts'

const lines = Array.from({length: 19}, (_, i) => i)
const stars = [3, 9, 15].flatMap(x => [3, 9, 15].map(y => y * 19 + x))
const cx = (p: number) => 40 + 40 * (p % 19)
const cy = (p: number) => 40 + 40 * Math.floor(p / 19)

const Grid = memo(function Grid({coords}: {coords: boolean}) {
  return <>
    <defs>
      <radialGradient id="black" cx=".32" cy=".22" r=".79">
        <stop stopColor="#545557"/><stop offset=".34" stopColor="#2c2d30"/>
        <stop offset=".8" stopColor="#111214"/><stop offset="1" stopColor="#050606"/>
      </radialGradient>
      <radialGradient id="white" cx=".32" cy=".23" r=".8">
        <stop stopColor="#fff"/><stop offset=".57" stopColor="#fafaf9"/>
        <stop offset=".88" stopColor="#e2e1dd"/><stop offset="1" stopColor="#bfbdb8"/>
      </radialGradient>
    </defs>
    <path d={lines.map(i => 'M' + cx(i) + ' 40v720M40 ' + cx(i) + 'h720').join('')}
      fill="none" stroke="#503214" strokeWidth="1.17"/>
    <rect x="40" y="40" width="720" height="720" fill="none" stroke="#503214" strokeWidth="1.65"/>
    {stars.map(p => <circle key={p} cx={cx(p)} cy={cy(p)} r="4.55" fill="#503214"/>)}
    {coords && lines.map(i => <g key={i} className="axis">
      <text x={cx(i)} y="22">{letters[i]}</text><text x={cx(i)} y="790">{letters[i]}</text>
      <text x="16" y={cx(i) + 6}>{19 - i}</text><text x="784" y={cx(i) + 6}>{19 - i}</text>
    </g>)}
  </>
})

function Piece({stone}: {stone: string}) {
  return <>
    <circle cy="2.2" cx="1" r="19.6" fill="#321b07" opacity=".34"/>
    <circle r="19.6" fill={stone === 'B' ? 'url(#black)' : 'url(#white)'} stroke="#35271344" strokeWidth=".65"/>
  </>
}

interface Props {
  frame: Frame
  moves: number[]
  coords: boolean
  numbers: boolean
  confirm: boolean
  onCoords: () => void
  onPoint?: (p: number) => void
  legal?: boolean[]
  scoring?: {marks: Marks, territory: Record<number, Color>}
}

export function Board({frame, moves, coords, numbers, confirm, onCoords, onPoint, legal, scoring}: Props) {
  const [focus, setFocus] = useState<number>()
  const [pending, setPending] = useState<number>()
  const [message, setMessage] = useState('')
  const valid = (p: number) => onPoint && (!legal || legal[p])
  const pointer = (e: MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const x = Math.round((e.clientX - box.left) * 20 / box.width) - 1
    const y = Math.round((e.clientY - box.top) * 20 / box.height) - 1
    if (x >= 0 && x < 19 && y >= 0 && y < 19) return x + y * 19
  }
  function pick(p?: number) {
    if (p === undefined || !onPoint) return
    setMessage('')
    setPending(undefined)
    if (!valid(p)) {
      setMessage(notation(p) + (frame.board[p] !== '.' ? ' is occupied' : ' is illegal'))
    } else if (confirm && !scoring && pending !== p) {
      setPending(p)
    } else {
      onPoint(p)
    }
  }
  function key(e: KeyboardEvent) {
    const p = focus ?? 180
    const next: Record<string, number> = {
      ArrowLeft: p % 19 ? p - 1 : p, ArrowRight: p % 19 === 18 ? p : p + 1,
      ArrowUp: p < 19 ? p : p - 19, ArrowDown: p >= 342 ? p : p + 19,
    }
    if (e.key in next) setFocus(next[e.key])
    else if (e.key === 'Enter' || e.key === ' ') pick(p)
    else if (e.key === 'Escape') setPending(undefined)
    else return
    e.preventDefault()
  }
  const ghost = pending ?? focus
  return <div className="board-column">
    <svg viewBox="0 0 800 800" className="board" role="application"
      aria-label={scoring ? '19 by 19 Go board. Use arrows and Enter to mark a group or assign territory.'
        : '19 by 19 Go board. Use arrow keys to move, Enter to play.'}
      tabIndex={onPoint ? 0 : -1} onKeyDown={key} onBlur={() => setFocus(undefined)}
      onPointerLeave={() => setFocus(undefined)}
      onPointerMove={e => {
        if (e.pointerType !== 'touch') setFocus(pointer(e))
        setMessage('')
      }}
      onClick={e => pick(pointer(e))} style={{cursor: onPoint ? 'pointer' : 'default'}}>
      <Grid coords={coords}/>
      {Array.from(frame.board, (stone, p) => {
        if (stone === '.') return null
        const n = moves.lastIndexOf(p) + 1
        const ink = stone === 'B' ? '#fff' : '#171919'
        return <g key={p} transform={`translate(${cx(p)} ${cy(p)})`} opacity={scoring?.marks.dead.includes(p) ? .35 : 1}>
          <Piece stone={stone}/>
          {!scoring && (numbers ? <text y="5.5" textAnchor="middle" fontSize={n > 99 ? 15 : 18}
            fontWeight="650" fill={ink}>{n}</text> : n === moves.length &&
            <circle r="8.6" stroke={ink} strokeWidth="2.5" fill="none"/>)}
        </g>
      })}
      {scoring && Object.entries(scoring.territory).map(([p, owner]) =>
        <rect key={p} x={cx(+p) - 7} y={cy(+p) - 7} width="14" height="14" fill={owner === 'B' ? '#171717' : 'white'}
          stroke={scoring.marks.owners[+p] ? '#246858' : 'none'} strokeWidth="2"/>)}
      {scoring && Object.entries(scoring.marks.owners).map(([p, owner]) => owner === 'neutral' &&
        <circle key={p} cx={cx(+p)} cy={cy(+p)} r="6" fill="#eabd7e" stroke="#605443" strokeWidth="2.5"/>)}
      {ghost !== undefined && onPoint && <g transform={`translate(${cx(ghost)} ${cy(ghost)})`}>
        {valid(ghost) && !scoring ? <g opacity=".56"><Piece stone={frame.turn}/></g> :
          <circle r="15" fill="none" stroke={scoring ? '#338074' : '#c54929'} strokeWidth="4"/>}
      </g>}
    </svg>
    <div className="board-foot">
      {pending !== undefined && onPoint ? <>
        <button className="small primary" onClick={() => pick(pending)}><Check/>Place at {notation(pending)}</button>
        <button className="small" onClick={() => setPending(undefined)}><X/>Cancel</button>
      </> : <>
        <span aria-live="polite">{message || <>19 × 19<i/>Japanese<i/>6.5 komi</>}</span>
        <span className="spacer"/>
        <span className="point" aria-live="polite">{focus !== undefined && notation(focus)}</span>
        <button className="coordinates" onClick={onCoords} aria-pressed={coords} aria-label="Coordinates">
          <Hash/><span>Coordinates</span>
        </button>
      </>}
    </div>
  </div>
}

export function MiniBoard({board}: {board: string}) {
  return <svg viewBox="0 0 20 20" className="mini" aria-hidden>
    <path d={lines.map(i => 'M' + (i + 1) + ' 1v18M1 ' + (i + 1) + 'h18').join('')} stroke="#55341099" strokeWidth=".08"/>
    {Array.from(board, (c, i) => c !== '.' && <circle key={i} cx={1 + i % 19} cy={1 + Math.floor(i / 19)}
      r=".5" fill={c === 'B' ? '#171717' : 'white'}/>)}
  </svg>
}
