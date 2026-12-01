"""Exercise the offline review with an installed headless Chromium, without a server."""

import argparse
import json
from pathlib import Path
import subprocess


CHECK = r"""
<script>
(() => {
 const checks=[];
 const check=(name,value)=>{checks.push({name,passed:!!value});if(!value)throw Error(name);};
 const $=id=>document.getElementById(id), change=(id,value)=>{$(id).value=value;$(id).dispatchEvent(new Event('change'));};
 try {
  const data=JSON.parse($('expanded-data').textContent),learning=JSON.parse($('learning-data').textContent);
  check('all main games',Object.values(data.ranks).reduce((n,r)=>n+r.games.length,0)===1000);
  check('all probe games',Object.values(data.probe).reduce((n,r)=>n+r.games.length,0)===10);
  check('historical E2/E3 context',learning.runs.length>=5);
  check('18 committed measurements',learning.runs.find(r=>r.current).training['history-16'].checkpoints.length===18);
  check('rank table',$('rank-table').querySelectorAll('tbody tr').length===5);
  for(const phase of ['ranks','probe']){
   change('phase',phase);
   for(const rank of ['12k','9k','6k','3k','1k']){
    change('rank',rank);change('outcome','all');const r=data[phase][rank];
    check(phase+rank+' selector count',$('game').options.length===r.games.length);
    for(const outcome of ['W','L','U']){
     const id=r.examples[outcome],buttons=[...$('examples').children],button=buttons[['W','L','U'].indexOf(outcome)];
     check(phase+rank+outcome+' category availability',button.disabled===!id);
     if(!id)continue;
     button.click();check(phase+rank+outcome+' first example',$('game').value===id);
     const game=r.games.find(g=>g.id===id);$('end').click();
     check(phase+rank+outcome+' ending cursor',Number($('move').value)===game.moves.length);
     const board=Array(361).fill('.');game.frames.forEach(f=>f.forEach(([i,v])=>board[i]=v));
     check(phase+rank+outcome+' ending board',$('board').querySelectorAll('[data-stone]').length===board.filter(s=>s!=='.').length);
     $('start').click();check('empty initial board',$('board').querySelectorAll('[data-stone]').length===0);
     $('next').click();check('next action',Number($('move').value)===1);
     $('previous').click();check('previous action',Number($('move').value)===0);
     $('next-pass').click();const p=game.moves.findIndex(m=>m[1]===361);
     check('first pass cursor',Number($('move').value)===(p<0?0:p+1));
     if(p>=0)check('pass displayed',$('move-label').textContent.includes('pass'));
    }
   }
  }
  change('phase','ranks');change('rank','1k');change('outcome','W');check('empty win category',$('game').options.length===0&&$('next').disabled);
  change('rank','12k');change('outcome','all');$('end').click();
  const current=learning.runs.find(r=>r.current);change('lr-run',current.id);
  for(const metric of ['nll','top1','value_mse']){change('lr-history-metric',metric);check('historical '+metric,$('lr-history-table').querySelectorAll('tbody tr').length>0);}
  check('page fits width '+JSON.stringify({width:innerWidth,scroll:document.documentElement.scrollWidth,wide:[...document.querySelectorAll('body *')].filter(n=>n.getBoundingClientRect().right>innerWidth+2).slice(0,8).map(n=>({tag:n.tagName,id:n.id,width:n.getBoundingClientRect().width}))}),document.documentElement.scrollWidth<=innerWidth+1);
  const result=document.createElement('pre');result.id='browser-check-result';result.textContent=JSON.stringify({status:'passed',checks,width:innerWidth,height:document.documentElement.scrollHeight});document.body.append(result);
 }catch(error){const result=document.createElement('pre');result.id='browser-check-result';result.textContent=JSON.stringify({status:'failed',checks,error:String(error)});document.body.append(result);}
})();
</script>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page")
    parser.add_argument("output")
    parser.add_argument("--chromium", required=True)
    parser.add_argument("--node", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(exist_ok=False)
    source = Path(args.page).read_text()
    results = []
    for width in (728, 390):
        for theme in ("light", "dark"):
            page = output / f"check-{theme}-{width}.html"
            page.write_text(source.replace("</body>", CHECK + "</body>"))
            command = [args.node, str(Path(__file__).with_name("history16_browser.cjs")), args.chromium,
                str(page), str(output / ("profile-" + theme + str(width))), str(width), theme,
                str(output / f"replay-{theme}-{width}.png")]
            run = subprocess.run(command, capture_output=True, text=True, timeout=90)
            (output / f"chrome-{theme}-{width}.log").write_text(run.stderr)
            result = json.loads(run.stdout) if run.stdout else {"status": "failed", "reason": "No browser result"}
            result.update(theme=theme, requested_width=width, exit_code=run.returncode)
            results.append(result)
            (output / "checks.json").write_text(json.dumps(results, indent=2) + "\n")
            if result["status"] != "passed" or run.returncode:
                raise RuntimeError(result)
    print(json.dumps({"status": "passed", "views": len(results), "checks": sum(len(r["checks"]) for r in results)}))


if __name__ == "__main__":
    main()
