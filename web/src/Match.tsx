import {useEffect, useRef, useState} from 'react'
import {ChevronsLeft, ChevronLeft, ChevronRight, ChevronsRight, CircleMinus, Download, Flag, Plus, RotateCcw, SkipForward, Undo2} from 'lucide-react'
import {PASS, colorName, component, notation, other, result, styleName, type Color} from './game.ts'
import {count, mark, regionAt, suggest, type Marks} from './count.ts'
import {download, play, reply, saveRank, type Match} from './client.ts'
import {ratedResult} from './rank.ts'
import {playerCard, profileName} from './persona.ts'
import {assets} from './assets.ts'
import {Banner, clickStone, Modal, PlayerDetails, Stone, type Prefs} from './controls.tsx'
import {Board} from './Board.tsx'

function RecordPanel({match, cursor, seek}: {match: Match, cursor: number, seek: (n: number) => void}) {
  const [error, setError] = useState('')
  const list = useRef<HTMLDivElement>(null)
  const moves = match.saved.game.moves
  const size = moves.length
  useEffect(() => {
    const box = list.current!
    const selected = box.querySelector<HTMLElement>('[aria-current=true]')
    if (selected) box.scrollTop = selected.offsetTop - box.clientHeight / 2 + 18
    else box.scrollTop = 0
  }, [cursor])
  return <div className="panel record">
    <div className="row">
      <h2>Moves <span>{size}</span></h2>
      <button className="export" onClick={() => download(match.saved.game).catch(e => setError(e.message))}>
        <Download size={16}/>SGF
      </button>
    </div>
    {error && <div role="alert">{error}</div>}
    <div className="moves" ref={list}>
      {!size && <p>Moves will appear here.</p>}
      {moves.map((a, i) => <button key={i} onClick={() => seek(i + 1)} aria-current={cursor === i + 1}>
        <span>{i + 1}</span><Stone color={i % 2 ? 'W' : 'B'}/>{notation(a)}
      </button>)}
    </div>
    <div className="navigation">
      <button aria-label="First position" disabled={!cursor} onClick={() => seek(0)}><ChevronsLeft/></button>
      <button aria-label="Previous move" disabled={!cursor} onClick={() => seek(cursor - 1)}><ChevronLeft/></button>
      <span>{cursor} / {size}</span>
      <button aria-label="Next move" disabled={cursor === size} onClick={() => seek(cursor + 1)}><ChevronRight/></button>
      <button aria-label="Last position" disabled={cursor === size} onClick={() => seek(size)}><ChevronsRight/></button>
    </div>
  </div>
}

interface Props {
  initial: Match
  prefs: Prefs
  coords: () => void
  gpu: boolean
}

export function MatchView({initial, prefs, coords, gpu}: Props) {
  const [match, setMatch] = useState(initial)
  const [review, seek] = useState<number>()
  const [resigning, setResigning] = useState(false)
  const [region, selectRegion] = useState<number>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const pending = useRef(false)
  const sound = useRef(prefs.sound)
  sound.current = prefs.sound
  const {saved: {game}, state} = match
  const {human, moves} = game
  const card = playerCard(game, assets.profiles)
  const cursor = review ?? moves.length
  const live = cursor === moves.length
  const frame = live ? state.frame : state.previous[cursor]
  const playing = state.status === 'playing'
  const thinking = playing && state.frame.turn !== human
  const active = live && playing && !thinking && !busy && !error && gpu
  const scoring = live && state.status === 'unresolved' ? count(frame, match.saved.marks) : undefined
  const regionSize = scoring && region !== undefined ? regionAt(frame.board, scoring.marks, region).length : 0
  const assignment = region !== undefined ? scoring?.marks.owners[region] ?? 'auto' : undefined
  const counted = !!ratedResult(match.saved)
  const last = moves[cursor - 1]

  function editCount(point: number) {
    if (!scoring || pending.current) return
    if (frame.board[point] === '.') selectRegion(point)
    else void submit(mark(frame.board, scoring.marks, point))
  }

  async function submit(action: number | 'resign' | 'undo' | 'rank' | Marks) {
    if (pending.current) return
    pending.current = true
    setBusy(true)
    try {
      const next = action === 'rank' ? await saveRank(match, !counted)
        : typeof action === 'object' ? await saveRank(match, counted, action) : await play(match, action)
      if (sound.current && typeof action === 'number' && action !== PASS) clickStone(state.frame.turn)
      if (action === 'undo') seek(undefined)
      setMatch(next)
    } catch (e) {
      setError(String(e))
    } finally {
      pending.current = false
      setBusy(false)
    }
  }

  useEffect(() => {
    if (!thinking || !gpu || error) return
    let cancelled = false
    reply(match).then(action => {
      if (!cancelled) void submit(action)
    }).catch(e => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [match, gpu, error, thinking])

  const mode = thinking && component(game)
  const searching = typeof mode === 'number'
  const title = !live ? 'Review' : !playing ? 'Game over' : searching ? 'Searching…' : thinking ? 'Thinking…' : 'Your turn'
  const subtitle = !live ? 'Move ' + cursor + ' of ' + moves.length
    : searching ? 'Comparing up to ' + mode + ' moves'
    : !playing ? result(state) : last === PASS ? colorName[other(frame.turn)] + ' passed'
    : colorName[frame.turn] + ' to play · Move ' + (cursor + 1)
  function player(c: Color) {
    const captures = frame.captures[c]
    return <div className="player">
      <Stone color={c}/>
      <div><strong>{c === human ? 'You' : game.persona ? profileName(game, assets.profiles) : 'KengGo'}</strong>
        <small>{captures} {captures === 1 ? 'capture' : 'captures'}</small></div>
    </div>
  }
  return <>
    <Board key={cursor + '-' + live} frame={frame} moves={moves.slice(0, cursor)}
      coords={prefs.coords} onCoords={coords} numbers={prefs.numbers} confirm={prefs.confirm}
      scoring={scoring} legal={scoring ? undefined : state.legal}
      onPoint={scoring && !error ? editCount : active ? submit : undefined}/>
    <aside className="side">
      <div className="panel">
        <Banner title={title} subtitle={subtitle}/>
        <div className="players">{player('B')}{player('W')}</div>
        <div className="actions">
          {!live ? <button className="primary" onClick={() => seek(undefined)}>Return to game</button>
          : playing ? <>
            <button className="primary" disabled={!active} onClick={() => submit(PASS)}><SkipForward/>Pass</button>
            <button disabled={!active || moves.length < 2} onClick={() => submit('undo')}><Undo2/>Undo</button>
            <button disabled={!active} onClick={() => setResigning(true)}><Flag/>Resign</button>
          </> : <>
            <a className="primary" href="#play"><Plus/>New game</a>
          {!game.persona && state.status === 'resolved' && state.outcome?.winner &&
              <button disabled={busy || !!error} onClick={() => submit('rank')}>
                {counted ? 'Remove from rank' : 'Use game for rank'}
              </button>}
          </>}
        </div>
        {error && <div className="fault" role="alert">{error} <button onClick={() => location.reload()}>Reload</button></div>}
        <div className="match-info">
          {game.rank} input<i/>{game.persona && game.style === 'tuned' ? 'Standard search' : styleName[game.style]}<i/>
          {card ? <PlayerDetails card={card} rank={game.rank}/> : game.persona ? 'Unrated' : 'Untimed'}
        </div>
      </div>
      {scoring && <div className="panel score">
        <div className="row"><h2>Manual count</h2>
          <button disabled={busy || !!error} onClick={() => submit(suggest(frame.board))}><RotateCcw size={15}/>Reset</button>
        </div>
        <p>Tap a stone to mark its group dead or alive. Tap an empty point to assign the whole region.</p>
        {scoring.marks.dead.length > 0 && <p className="dead-summary">
          {scoring.marks.dead.length <= 3 ? scoring.marks.dead.map(notation).join(', ') : scoring.marks.dead.length + ' stones'} marked dead
        </p>}
        <div className="row totals" aria-live="polite">
          <b><Stone color="B"/>Black {scoring.score.B}</b><b><Stone color="W"/>White {scoring.score.W}</b>
        </div>
        <small>Includes captures and komi. Official result unresolved.</small>
        <div className="rank-count">
          <p aria-live="polite">{scoring.leader === human ? 'You lead' : 'KengGo leads'} by {scoring.margin}.
            {counted ? ' Included in your rank. Edits update this result.' : ' Not included in your rank.'}</p>
          {!game.persona && <button disabled={busy || !!error} onClick={() => submit('rank')}>
            {counted ? 'Remove from rank' : 'Use count for rank'}
          </button>}
        </div>
      </div>}
      <RecordPanel match={match} cursor={cursor} seek={n => seek(n === moves.length ? undefined : n)}/>
    </aside>
    {scoring && region !== undefined && <Modal title="Assign territory" close={() => selectRegion(undefined)}>
      <p>{notation(region)} · {regionSize} {regionSize === 1 ? 'point' : 'connected points'} · {scoring.territory[region] ? colorName[scoring.territory[region]] : 'Neutral'}</p>
      <div className="territory-options">
        {(['B', 'W', 'neutral', 'auto'] as const).map(owner =>
          <button key={owner} aria-pressed={assignment === owner} onClick={() => {
            selectRegion(undefined)
            if (assignment !== owner) void submit(mark(frame.board, scoring.marks, region, owner))
          }}>
            {owner === 'neutral' ? <><CircleMinus size={18}/>Neutral</> : owner === 'auto' ? <><RotateCcw size={18}/>Automatic</>
              : <><Stone color={owner}/>{colorName[owner]}</>}
          </button>)}
      </div>
    </Modal>}
    {resigning && <Modal title="Resign this game?" close={() => setResigning(false)}>
      {game.persona ? <p>Personality games are unrated.</p> :
        <p>This loss will count toward your rank. You can choose <b>Remove from rank</b> after the game.</p>}
      <div className="actions"><button onClick={() => setResigning(false)}>Cancel</button>
        <button className="danger" onClick={() => {setResigning(false); void submit('resign')}}>Resign game</button>
      </div>
    </Modal>}
  </>
}
