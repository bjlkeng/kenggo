import {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Download, ExternalLink, Plus, Settings as Gear, Volume2, VolumeX} from 'lucide-react'
import {defaultStyle, empty, personalStyle, type Color, type Settings, type Style} from './game.ts'
import {ready, resume, start, type Match} from './client.ts'
import {Board} from './Board.tsx'
import {defaults, Modal, Preferences, Setup, clickStone, enableSound, type Prefs} from './controls.tsx'
import {Library} from './History.tsx'
import {Help} from './Help.tsx'
import {MatchView} from './Match.tsx'
import {assets, icon, licenses, local, prepareOffline, saveCopy} from './assets.ts'
import {profileKey} from './persona.ts'
import './style.css'

const playerMix = !!assets.profiles?.joint && Object.values(assets.profiles.ranks).every(level =>
  Object.entries(level).every(([code, profile]) => code === 'default' || profile.card?.matched))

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
  const [profile, setProfile] = useState(assets.profiles ? 'random' : '')
  const [preferred, setStyle] = useState<Style>(playerMix ? 'matched' : defaultStyle)
  const style = profile === 'default' && preferred === 'matched' ? defaultStyle : preferred
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)
  const active = useRef(true)
  useEffect(() => () => { active.current = false }, [])

  async function begin(settings: Settings, first?: number) {
    if (starting) return
    setStarting(true)
    try {
      let code = profile
      if (assets.profiles && code === 'random') {
        const players = Object.keys(assets.profiles.ranks[rank]).filter(key => key !== 'default')
        code = players[Math.floor(Math.random() * players.length)]
      }
      const persona = assets.profiles && code ? profileKey(assets.profiles, rank, code) : undefined
      const card = assets.profiles?.ranks[rank][code]?.card
      const trial = personalStyle(settings.style) ? card?.[settings.style] : undefined
      const revised = settings.style === 'matched' && card?.priorMix
      const {saved} = await start({...settings, ...(persona && {persona}), ...(trial && {trial}),
        ...(revised && {mixVersion: 4})}, first)
      if (!active.current) return
      if (first !== undefined && prefs.sound) clickStone('B')
      location.hash = 'game/' + saved.id
    } catch (e) {
      setError('Could not start a saved game. Check your browser storage. ' + String(e))
      setStarting(false)
    }
  }
  return <>
    <Board key={color} frame={empty} moves={[]} confirm={prefs.confirm} coords={prefs.coords} numbers={false} onCoords={coords}
      onPoint={gpu && !starting && color === 'B' ? p => begin({human: 'B', rank, style}, p) : undefined}/>
    <div className="side">
      <Setup {...{color, setColor, rank, setRank, style, setStyle, profile, setProfile}}
        profiles={assets.profiles} playerMix={playerMix} start={begin} disabled={starting || !gpu}/>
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
  const [offline, setOffline] = useState<'loading' | 'ready' | 'unavailable'>('loading')
  const [dialog, setDialog] = useState<'device' | 'preferences' | 'help' | 'menu'>()
  const [prefs, setPrefs] = useState(initialPrefs)
  const library = hash === '#history'
  const id = hash.startsWith('#game/') ? hash.slice(6) : ''
  useEffect(() => {
    ready().then(setRenderer).catch(e => setError(e.message))
    if (!local) prepareOffline().then(() => setOffline('ready'), () => setOffline('unavailable'))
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
  const tools = <>
    <button aria-haspopup="dialog" onClick={() => setDialog('help')}>Help</button>
    <button className={renderer ? 'device ready' : 'device'} aria-haspopup="dialog" onClick={() => setDialog('device')}>About</button>
    <button aria-label="Sound" aria-pressed={prefs.sound} title="Sound" onClick={() => toggle('sound')}>
      {prefs.sound ? <Volume2/> : <VolumeX/>}<span>Sound</span>
    </button>
    <button aria-label="Settings" title="Settings" aria-haspopup="dialog" onClick={() => setDialog('preferences')}>
      <Gear/><span>Settings</span>
    </button>
  </>
  return <div onPointerDownCapture={() => prefs.sound && enableSound()}>
    <header>
      <div className="header-inner">
        <a className="brand" href="#play" aria-label="KengGo"><img src={icon} alt=""/><span>KengGo</span></a>
        <nav>
          <a href={id ? hash : '#play'} aria-current={!library ? 'page' : undefined}>Play</a>
          <a href="#history" aria-current={library ? 'page' : undefined}>History</a>
        </nav>
        <span className="spacer"/>
        {id && <a className="new" href="#play" aria-label="New game"><Plus/><span>New game</span></a>}
        {dialog !== 'menu' && <div className="tools">{tools}</div>}
        <button className="menu" aria-label="Menu" aria-haspopup="dialog" onClick={() => setDialog('menu')}>
          <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true">
            <path d="M3 7h16M3 15h16" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round"/>
          </svg>
        </button>
      </div>
    </header>
    {error && !library && <div className="gpu-fault fault" role="alert">{error} <button onClick={() => location.reload()}>Retry</button></div>}
    {library ? <Library unrated={assets.profiles?.joint}/> : <main className="desk">
      {id ? <SavedGame key={id} id={id} {...props}/> : <Desk {...props}/>}
    </main>}
    {dialog === 'menu' && <Modal title="Menu" close={() => setDialog(undefined)}>
      <div className="menu-items">{tools}</div>
    </Modal>}
    {dialog && dialog !== 'menu' && <Modal title={{device: 'About KengGo', preferences: 'Settings', help: 'How to play'}[dialog]} close={() => setDialog(undefined)}>
      {dialog === 'help' ? <Help joint={assets.profiles?.joint} playerMix={playerMix}/> : dialog === 'preferences' ? <>
        <Preferences prefs={prefs} toggle={toggle}/>
        <button className="export" onClick={() => setDialog('device')}>About KengGo</button>
      </> : <div className="about">
        {assets.profiles?.joint ? <>
          <p>This private model learned player preferences and move prediction together. Training used 18,213 KGS games and earlier moves from 60 historical accounts.</p>
          <p>Each rank has ten profiles fitted from 40 games each. Names are fictional. The first letter matches the earlier profile code. Default uses the same network with no player adjustment. All games here are unrated.</p>
        </> : <>
        <p>KengGo is an open-source experiment in teaching a computer to play Go like a person. It learned to predict moves from 18,213 games on the KGS Go Server.</p>
        <p>Try <strong>12k</strong> for an easier game and work toward <strong>1k</strong> for a tougher one. These levels are approximate. They haven’t been verified against human ranks.</p>
        </>}
        <h3>How KengGo plays</h3>
        <p>KengGo looks at the board and the last 16 moves to predict what a player at your chosen level might do. With <strong>Search</strong> on, it sometimes uses a second model from KataGo to compare five or eight possible moves.</p>
        <div className="about-links">
          <a href="https://github.com/bjlkeng/kenggo" target="_blank" rel="noreferrer">View on GitHub <ExternalLink size={14}/></a>
          <a href={licenses} target="_blank" rel="noreferrer">Software and model licenses <ExternalLink size={14}/></a>
        </div>
        <h3>Playing on this device</h3>
        <p>Your browser uses your graphics card to choose moves. Games stay on your device. Clearing site data erases your games. A downloaded copy has its own history.</p>
        <div className="offline">
          <strong>{local ? 'Standalone copy' : offline === 'ready' ? 'Ready offline'
            : offline === 'loading' ? 'Preparing offline play…' : 'Offline cache unavailable'}</strong>
          {!local && (offline === 'ready'
            ? <button className="export" onClick={() => saveCopy().catch(() => setOffline('unavailable'))}><Download size={16}/>Save offline copy</button>
            : <a className="export" href="./KengGo.html" download="KengGo.html"><Download size={16}/>Save offline copy</a>)}
        </div>
        <details>
          <summary>Model and device details</summary>
          <p>The move model trained for {assets.profiles?.joint ? '98,906' : '93,756'} steps. Both models run locally with WebGL 2. KengGo checks legal moves and counts the score.</p>
          <p className="renderer">{renderer || error || 'Loading model…'}</p>
        </details>
      </div>}
    </Modal>}
  </div>
}

createRoot(document.getElementById('root')!).render(<App/>)
