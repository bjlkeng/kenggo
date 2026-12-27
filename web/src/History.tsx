import {useEffect, useState} from 'react'
import {ChevronRight, CircleCheck, CircleHelp, CircleMinus, Download, History, Plus, Trash2} from 'lucide-react'
import {colorName, styleDetail, styleName} from './game.ts'
import {profileName} from './persona.ts'
import {assets} from './assets.ts'
import {download, forget, history, setHistoryRank, type Saved} from './client.ts'
import {MiniBoard} from './Board.tsx'
import {Modal} from './controls.tsx'
import {canRank, estimate, provisionalGames, ratedResult} from './rank.ts'

function Rank({games}: {games: Saved[]}) {
  const [info, show] = useState(false)
  const rank = estimate(games)
  const n = rank ? rank.wins + rank.losses : 0
  return <section className="panel rank" aria-label="KengGo rank estimate">
    <div>
      <h2>KengGo rank estimate
        <button className="hint" aria-label="About rank estimates" onClick={() => show(true)}><CircleHelp size={17}/></button>
      </h2>
      {rank ? <>
        <div className="level">
          <strong>{rank.median}k</strong>
          {n < provisionalGames && <span>Provisional</span>}
          {(rank.median === 1 || rank.median === 12) && <span>Scale limit</span>}
        </div>
        <p>{n} {n === 1 ? 'game' : 'games'} · {rank.wins} {rank.wins === 1 ? 'win' : 'wins'} · {rank.losses} {rank.losses === 1 ? 'loss' : 'losses'}</p>
      </> : <p>Unrated · No games count toward your rank yet.</p>}
    </div>
    {rank && <div className="range">
      <div className="row">90% range <b>{rank.weak === rank.strong ? rank.weak + 'k' : rank.weak + 'k to ' + rank.strong + 'k'}</b></div>
      <div className="scale" aria-hidden>
        {Array.from({length: 12}, (_, i) => 12 - i).map(k =>
          <span key={k} className={k === rank.median ? 'median' : k <= rank.weak && k >= rank.strong ? 'inside' : ''}/>)}
      </div>
      <div className="row"><small>12k</small><small>Experimental levels</small><small>1k</small></div>
    </div>}
    {info && <Modal title="About your estimate" close={() => show(false)}>
      <p>This estimates which KengGo level you could beat about half the time. The levels are experimental. They haven’t been calibrated to human ranks.</p>
      <p>Close scores keep a provisional estimate near the levels you played. Larger wins or losses move it further. The margin matters less with each result. From {provisionalGames} games on, only wins, losses and opponent levels count.</p>
      <p>Scores and resignations count automatically. A resignation counts as a loss without a point margin. After two passes, check the manual count. Corrections update your rank.</p>
      <p>Check each game’s level and playing style in History. Choose <b>Remove from rank</b> to leave a game out, even if you edit the score later. To include it again, choose <b>Use count for rank</b> or <b>Use game for rank</b>.</p>
      <p>The 90% range shows uncertainty on the 12k to 1k scale. It assumes the levels are accurate and treats both colors and all styles equally. Your strength could fall outside the scale.</p>
    </Modal>}
  </section>
}

export function Library({unrated}: {unrated?: boolean}) {
  const [games, setGames] = useState<Saved[]>()
  const [remove, setRemove] = useState<Saved | Saved[]>()
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  function refresh() {
    return history().then(setGames).catch(() => setError('Cannot read saved games. Check browser storage permissions.'))
  }
  async function changeRank(saved: Saved, include: boolean) {
    setSaving(true)
    setError('')
    try {
      await setHistoryRank(saved, include)
    } catch (e) {
      setError(String(e))
    } finally {
      await refresh()
      setSaving(false)
    }
  }
  useEffect(() => {
    refresh()
    window.addEventListener('focus', refresh)
    return () => window.removeEventListener('focus', refresh)
  }, [])
  return <main className="library">
    <div className="row">
      <div><h1>History</h1><p>Games saved in this browser</p></div>
      <a className="primary" href="#play"><Plus/>New game</a>
    </div>
    {games && !unrated && <Rank games={games}/>}
    {games && games.length > 0 && <div className="row saved-games">
      <h2>Saved games ({games.length})</h2>
      <button onClick={() => setRemove(games)}><Trash2 size={16}/>Clear history</button>
    </div>}
    {error && <p role="alert">{error}</p>}
    {games?.length === 0 && <div className="panel blank">
      <History size={32}/><h2>No saved games yet</h2>
      <p>Start a game to save your moves here automatically.</p>
    </div>}
    {games?.map(saved => {
      const {game, id, updated, summary, board} = saved
      const rated = ratedResult(saved)
      const manual = saved.rankResult?.source === 'manual' && rated
      return <article className="panel library-game" key={id}>
        <a href={'#game/' + id}>
          <MiniBoard board={board}/>
          <div>
            <small>{new Date(updated).toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'short'})}</small>
            <div className="game-result">
              <h2>{summary}</h2>
              {rated
                ? <span className="included"><CircleCheck size={14}/>Included in rank</span>
                : <span><CircleMinus size={14}/>Not included in rank</span>}
            </div>
            {manual && <p className="manual">Manual {manual.winner === game.human ? 'win' : 'loss'}
              {manual.margin !== undefined && ` by ${manual.margin} points`}</p>}
            <p>You as {colorName[game.human]} · {game.rank} input · {game.moves.length} {game.moves.length === 1 ? 'move' : 'moves'}</p>
            <p className="saved-style"><strong>{game.persona && profileName(game, assets.profiles) + ' · '}{game.persona && game.style === 'tuned' ? 'Standard search' : styleName[game.style]}
              {(game.style === 'five' || game.style === 'eight') && ' candidates'}</strong> · {styleDetail(game.style, game.rank, game.trial)}</p>
          </div>
          <ChevronRight/>
        </a>
        <div className="game-actions">
          {canRank(game) && <button className="rank-action" disabled={saving} onClick={() => changeRank(saved, !rated)}>
            {rated ? 'Remove from rank' : summary === 'Two passes' ? 'Use count for rank' : 'Use game for rank'}
          </button>}
          <button className="icon" title="Download SGF" aria-label="Download SGF"
            onClick={() => download(game).catch(e => setError(e.message))}><Download/></button>
          <button className="icon" title="Delete game" aria-label="Delete game" onClick={() => setRemove(saved)}><Trash2/></button>
        </div>
      </article>
    })}
    {remove && <Modal title={Array.isArray(remove) ? 'Clear history?' : 'Delete saved game?'} close={() => setRemove(undefined)}>
      {unrated ? <p>Deleting the selected games permanently removes them from this browser.</p> : Array.isArray(remove)
        ? <p>This permanently deletes {remove.length === 1 ? 'the saved game' : 'all ' + remove.length + ' saved games'} from this browser, including unfinished games, and resets your rank estimate. Your settings stay the same.</p>
        : <p>This will permanently remove the game and its moves from this browser and update your rank estimate.</p>}
      <div className="actions"><button onClick={() => setRemove(undefined)}>Cancel</button>
        <button className="danger" onClick={async () => {
          setRemove(undefined)
          setError('')
          try { await forget(remove) } catch (e) { setError(String(e)) }
          refresh()
        }}>{Array.isArray(remove) ? 'Clear history' : 'Delete game'}</button>
      </div>
    </Modal>}
  </main>
}
