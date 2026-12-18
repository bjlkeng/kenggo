import {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import {History, LayoutGrid, Plus, Settings as Gear, Volume2, VolumeX} from 'lucide-react'
import {empty, type Color, type Settings, type Style} from './game.ts'
import {ready, resume, start, type Match} from './client.ts'
import {Board} from './Board.tsx'
import {defaults, Modal, Preferences, Setup, clickStone, enableSound, type Prefs} from './controls.tsx'
import {Library} from './History.tsx'
import {MatchView} from './Match.tsx'
import './style.css'

function initialPrefs(): Prefs {
  try {
    return {...defaults, ...JSON.parse(localStorage.getItem('kenggo.preferences') ?? '{}')}
  } catch { return defaults }
}

interface DeskProps {
  gpu: boolean
  prefs: Prefs
  coords: () => void
}

function Desk({gpu, prefs, coords}: DeskProps) {
  const [color, setColor] = useState<Color | 'random'>('B')
  const [rank, setRank] = useState('6k')
  const [style, setStyle] = useState<Style>('soft')
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)
  const active = useRef(true)
  useEffect(() => () => { active.current = false }, [])

  async function begin(settings: Settings, first?: number) {
    if (starting) return
    setStarting(true)
    try {
      const {saved} = await start(settings, first)
      if (!active.current) return
      if (first !== undefined && prefs.sound) clickStone('B')
      location.hash = 'game/' + saved.id
    } catch (e) {
      setError('Could not start a saved game. Check your connection and browser storage. ' + String(e))
      setStarting(false)
    }
  }
  return <>
    <Board key={color} frame={empty} moves={[]} confirm={prefs.confirm} coords={prefs.coords} numbers={false} onCoords={coords}
      onPoint={gpu && !starting && color === 'B' ? p => begin({human: 'B', rank, style}, p) : undefined}/>
    <div className="side">
      <Setup {...{color, setColor, rank, setRank, style, setStyle}} start={begin} disabled={starting || !gpu}/>
      {error && <p className="fault" role="alert">{error}</p>}
    </div>
  </>
}

function SavedGame({id, ...props}: DeskProps & {id: string}) {
  const [match, setMatch] = useState<Match>()
  const [error, setError] = useState('')
  useEffect(() => {
    resume(id).then(setMatch).catch(e => setError(e.message))
  }, [id])
  if (error) return <div className="fault" role="alert">{error} <a href="#history">Back to history</a></div>
  if (!match) return <p>Opening game…</p>
  return <MatchView initial={match} {...props}/>
}

function App() {
  const [hash, setHash] = useState(location.hash)
  const [renderer, setRenderer] = useState('')
  const [error, setError] = useState('')
  const [dialog, setDialog] = useState<'device' | 'preferences'>()
  const [prefs, setPrefs] = useState(initialPrefs)
  const library = hash === '#history'
  const id = hash.startsWith('#game/') ? hash.slice(6) : ''
  useEffect(() => {
    ready().then(setRenderer).catch(e => setError(e.message))
    const change = () => {
      setHash(location.hash)
      setDialog(undefined)
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])

  const toggle = (key: keyof Prefs) => {
    const next = {...prefs, [key]: !prefs[key]}
    setPrefs(next)
    if (key === 'sound' && next.sound) {
      enableSound()
      clickStone('B')
    }
    try { localStorage.setItem('kenggo.preferences', JSON.stringify(next)) } catch { /* Session only. */ }
  }
  const props = {prefs, coords: () => toggle('coords'), gpu: Boolean(renderer)}
  return <div onPointerDownCapture={() => prefs.sound && enableSound()}>
    <header>
      <div className="header-inner">
        <a className="brand" href="#play"><img src="/mark.svg" alt=""/>KengGo</a>
        <nav>
          <a href={id ? hash : '#play'} aria-current={!library ? 'page' : undefined}><LayoutGrid/>Play</a>
          <a href="#history" aria-current={library ? 'page' : undefined}><History/>History</a>
        </nav>
        <span className="spacer"/>
        {id && <a className="new" href="#play" aria-label="New game"><Plus/><span>New game</span></a>}
        <button className={'device ' + (renderer ? 'ready' : '')} onClick={() => setDialog('device')}>
          <b/>{renderer ? 'WebGL ready' : error ? 'GPU unavailable' : 'Loading model…'}
        </button>
        <button className="icon" aria-label="Sound" aria-pressed={prefs.sound} title="Sound" onClick={() => toggle('sound')}>
          {prefs.sound ? <Volume2/> : <VolumeX/>}
        </button>
        <button className="icon" aria-label="Settings" title="Settings" onClick={() => setDialog('preferences')}><Gear/></button>
      </div>
    </header>
    {error && !library && <div className="gpu-fault fault" role="alert">{error} <button onClick={() => location.reload()}>Retry</button></div>}
    {library ? <Library/> : <main className="desk">
      {id ? <SavedGame key={id} id={id} {...props}/> : <Desk {...props}/>}
    </main>}
    {dialog && <Modal title={dialog === 'device' ? 'Browser model' : 'Settings'} close={() => setDialog(undefined)}>
      {dialog === 'preferences' ? <>
        <Preferences prefs={prefs} toggle={toggle}/>
        <button className="export" onClick={() => setDialog('device')}>About the browser model</button>
      </> : <>
        <p>KengGo runs on your GPU through WebGL 2. This is the 93,756-step model trained from scratch on 18,213 KGS games. It considers the last 16 moves.</p>
        <p>Search uses KengGo’s WebGL implementation and KataGo’s trained weights to estimate the lead after each candidate move. The first search downloads an extra 11.9 MB.</p>
        <p>KengGo’s own rules and territory counter handle the end of the game. Search estimates never decide the final score.</p>
        <p>The rules service checks your moves over Tailscale. Game history is saved in this browser. Clearing site data removes saved games.</p>
        <p className="renderer">{renderer || error || 'Loading…'}</p>
        <a className="export" href="/licenses.txt" target="_blank" rel="noreferrer">Software and model licenses</a>
      </>}
    </Modal>}
  </div>
}

createRoot(document.getElementById('root')!).render(<App/>)
