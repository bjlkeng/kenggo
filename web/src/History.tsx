import {useEffect, useState} from 'react'
import {ChevronRight, Download, History, Plus, Trash2} from 'lucide-react'
import {colorName} from './game.ts'
import {download, forget, history, type Saved} from './client.ts'
import {MiniBoard} from './Board.tsx'
import {Modal} from './controls.tsx'

export function Library() {
  const [games, setGames] = useState<Saved[]>()
  const [remove, setRemove] = useState<Saved>()
  const [error, setError] = useState('')
  useEffect(() => {
    history().then(setGames).catch(() => setError('Cannot read saved games. Check browser storage permissions.'))
  }, [])
  return <main className="library">
    <div className="row">
      <div><h1>History</h1><p>Games saved in this browser</p></div>
      <a className="primary" href="#play"><Plus/>New game</a>
    </div>
    {error && <p role="alert">{error}</p>}
    {games?.length === 0 && <div className="panel blank">
      <History size={32}/><h2>No saved games yet</h2>
      <p>Start a game to save your moves here automatically.</p>
    </div>}
    {games?.map(saved => {
      const {game, id, updated, summary, board} = saved
      return <article className="panel library-game" key={id}>
        <a href={'#game/' + id}>
          <MiniBoard board={board}/>
          <div>
            <small>{new Date(updated).toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'short'})}</small>
            <h2>{summary}</h2>
            <p>You as {colorName[game.human]} · {game.rank} input · {game.style === 'top' ? 'Top move' : 'Varied'} · {game.moves.length} moves</p>
          </div>
          <ChevronRight/>
        </a>
        <div>
          <button className="icon" title="Download SGF" aria-label="Download SGF"
            onClick={() => download(game).catch(e => setError(e.message))}><Download/></button>
          <button className="icon" title="Delete game" aria-label="Delete game" onClick={() => setRemove(saved)}><Trash2/></button>
        </div>
      </article>
    })}
    {remove && <Modal title="Delete saved game?" close={() => setRemove(undefined)}>
      <p>This will permanently remove the game and its moves from this browser.</p>
      <div className="actions"><button onClick={() => setRemove(undefined)}>Cancel</button>
        <button className="danger" onClick={async () => {
          setRemove(undefined)
          try {
            await forget(remove)
            setGames(await history())
          } catch (e) { setError(String(e)) }
        }}>Delete game</button>
      </div>
    </Modal>}
  </main>
}
