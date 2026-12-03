"""Independently rebuild the wave statistics and exercise the exported offline controls."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from kenggo.checkpoints import file_hash, read_json, save_json
from kenggo.continuation_data import read
from kenggo.learning_review import read_review


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)


def independently_score(values, report, seed, *, comparison=False):
    n = len(values)
    key = "gain_bounds" if comparison else "score_bounds"
    if not n:
        assert report[key] is None and report["interval"] is None
        return
    values = np.asarray(values)
    draws = np.random.default_rng(seed).integers(n, size=(10_000, n))
    means = values.mean(axis=0)
    distribution = values[draws].mean(axis=1)
    interval = [np.quantile(distribution[:, 0], .025), np.quantile(distribution[:, 1], .975)]
    for column, sign in enumerate((-1, 1)):
        if np.all(values[:, column] == values[0, column]):
            width = 2 if comparison else 1
            distance = width * math.sqrt(math.log(40) / (2 * n))
            interval[column] = np.clip(means[column] + sign * distance, -int(comparison), 1)
    close(report[key], means)
    close(report["interval"], interval)


def cell_evidence(grouped, rank, arm, cell, seed):
    outcomes = {"B": Counter(), "W": Counter()}
    by_wave = []
    for wave in range(1, cell["pairs"] + 1):
        pair = grouped[rank, arm, wave]
        assert set(pair) == {"B", "W"} and pair["B"][0] == pair["W"][0]
        pair_scores = []
        for color in ("B", "W"):
            _, outcome, verified = pair[color]
            counts = outcomes[color]
            counts[outcome] += 1
            counts["N"] += 1
            counts["missing"] += not verified
            low = float(outcome == "W") + .5 * (outcome == "D")
            pair_scores.append([low, low + (outcome == "U")])
        by_wave.append(pair_scores)
    color_values = np.array(by_wave).reshape(-1, 2, 2)
    pair_values = color_values.mean(axis=1)
    for i, color in enumerate(("B", "W")):
        stored = cell["by_color"][color]
        assert all(outcomes[color][k] == v for k, v in stored["counts"].items())
        independently_score(color_values[:, i, :], stored, seed)
    total = outcomes["B"] + outcomes["W"]
    assert all(total[k] == v for k, v in cell["counts"].items())
    independently_score(pair_values, cell, seed)
    return pair_values


def match_evidence(summary, config):
    counts = Counter()
    used_seeds = {}
    for stage in ("screen", "confirmation"):
        grouped = defaultdict(dict)
        for game in summary["games"][stage]:
            outcome = game["result"]
            assert game["verified"] or outcome == "U"
            block = (stage, game["rank"], game["wave"])
            assert used_seeds.setdefault(game["seed"], block) == block
            group = grouped[game["rank"], game["arm"], game["wave"]]
            assert game["color"] not in group
            group[game["color"]] = (game["seed"], outcome, game["verified"])
        for rank in config["ranks"]:
            scores = {}
            arms = summary[stage][rank]
            for arm, cell in arms.items():
                scores[arm] = cell_evidence(grouped, rank, arm, cell, config["bootstrap_seed"])
                counts["cells"] += 1
                counts["games"] += cell["counts"]["N"]
            if stage == "screen":
                for wave in range(1, max(c["pairs"] for c in arms.values()) + 1):
                    assert len({grouped[rank, arm, wave]["B"][0] for arm in arms}) == 1
                for arm, baselines in summary["contrasts"][rank].items():
                    for baseline, report in baselines.items():
                        gain = scores[arm] - scores[baseline][:, ::-1]
                        independently_score(gain, report, config["bootstrap_seed"], comparison=True)
                        counts["paired_contrasts"] += 1
    assert counts["games"] == sum(len(games) for games in summary["games"].values())
    return dict(counts)


def check_agreement(arms, estimates, draws, stored):
    for column, arm in enumerate(arms):
        metric = stored[arm]["agreement"]
        close([metric["estimate"], *metric["interval"]],
              [estimates[column], *np.quantile(draws[:, column], [.025, .975])])


def human_evidence(summary, config):
    total = 0
    arms = config["arm_order"]
    for rank, human in summary["human"].items():
        if human["result"] is None:
            continue
        original = read(human["result"])
        rows_file = Path(human["rows"]["path"])
        assert file_hash(rows_file) == human["rows"]["sha256"]
        by_scope = defaultdict(lambda: defaultdict(list))
        with rows_file.open() as stream:
            for line in stream:
                row = json.loads(line)
                assert row["rank"] == rank
                by_scope[row["scope"]][row["game"]].append(
                    [float(row["arms"][arm]["action"] == row["human_action"]) for arm in arms])
                total += 1
        rng = np.random.default_rng(original["bootstrap_seed"])
        points, draws = [], []
        for scope, games in sorted(by_scope.items()):
            averages = np.array([np.mean(games[game], axis=0) for game in sorted(games)])
            point = averages.mean(axis=0)
            indices = rng.integers(len(games), size=(10_000, len(games)))
            samples = averages[indices].mean(axis=1)
            check_agreement(arms, point, samples, human["cohorts"][scope]["arms"])
            points.append(point)
            draws.append(samples)
        if original["missing_cohorts"]:
            assert all(h["agreement"]["estimate"] is None for h in human["overall"].values())
        else:
            check_agreement(arms, np.mean(points, axis=0), np.mean(draws, axis=0), human["overall"])
    return total


def eligible(cell):
    counts, coverage = cell["counts"], cell["coverage"]
    return (counts["N"] > 0 and counts["N"] == coverage["verified"] and counts["missing"] == 0
            and 10 * counts["U"] <= counts["N"] and coverage["faults"] == coverage["failed_jobs"] == 0)


def check_choices(summary, config):
    for rank in config["ranks"]:
        cells = summary["screen"][rank]
        eligible_arms = [arm for arm in config["arm_order"] if eligible(cells[arm])]
        decision = summary["selection"]["decisions"][rank]
        assert eligible_arms == decision["eligible"]
        if eligible_arms:
            distances = {}
            for arm in eligible_arms:
                c = cells[arm]["counts"]
                low = Fraction(2 * c["W"] + c["D"], 2 * c["N"])
                high = low + Fraction(c["U"], c["N"])
                distances[arm] = max(abs(low - Fraction(1, 2)), abs(high - Fraction(1, 2)))
            threshold = min(distances.values()) + Fraction(1, 20)
            shortlist = [arm for arm in eligible_arms if distances[arm] <= threshold]
            assert shortlist == decision["shortlist"]
            human = summary["human"][rank]["overall"]
            estimates = [human.get(arm, {}).get("agreement", {}).get("estimate") for arm in shortlist]
            chosen = shortlist[estimates.index(max(estimates))] if None not in estimates else shortlist[0]
            assert decision["selected"] == chosen and not decision["fallback"]
        else:
            chosen = "greedy"
            assert decision["selected"] is None and decision["fallback"]
        assert summary["selection"]["selected"][rank] == chosen
        assert list(summary["confirmation"][rank]) == [chosen]
        cell = summary["confirmation"][rank][chosen]
        status = "inconclusive"
        if not eligible(cell):
            status = "unavailable"
        elif not eligible_arms:
            status = "diagnostic_fallback"
        elif cell["pairs"] >= 20:
            lo, hi = cell["interval"]
            if .4 <= lo <= hi <= .6:
                status = "supported"
            elif hi < .4:
                status = "too_weak"
            elif lo > .6:
                status = "too_strong"
        verdict = summary["verdicts"][rank]
        assert status == verdict["status"] and verdict["recommended"] == (chosen if status == "supported" else None)
    return len(config["ranks"])


BROWSER = r"""
<script>
(()=>{
 const checks=[],errors=[], by=id=>document.getElementById(id);
 function check(name,ok){checks.push({name,passed:!!ok});if(!ok)throw Error(name)}
 function choose(id,v){by(id).value=v;by(id).dispatchEvent(new Event('change'))}
 try{
  check('fits viewport',document.documentElement.scrollWidth<=innerWidth+2);
  const plotted=document.querySelectorAll('#confirmation-plot .forest-row');
  check('one plotted row for each kyu rank',plotted.length===12);
  for(const row of plotted){
   const track=row.querySelector('.plot-track');
   check('visible verdict and verified denominator',row.querySelectorAll('small').length>=2
    && /fresh pairs? · \d+\/\d+ games verified/.test(row.textContent));
   check('interval or missing fresh sample',track
    ? track.querySelector('.whisker') && track.querySelector('.point') && track.querySelector('.unknown')
    : row.textContent.includes('No fresh pairs'));
  }
  if(by('expanded-data')){
   const d=JSON.parse(by('expanded-data').textContent);
   check('all rank/config rows',document.querySelectorAll('#screen-grid tbody tr').length===d.ranks.length*d.arms.length);
   const hist=JSON.parse(by('learning-data').textContent);
   check('evaluation only',Object.keys(hist.runs.find(r=>r.current).training).length===0);
   check('separate training curves',hist.runs.find(r=>r.id===d.source_learning_id).training['target-rank-16'].selected_step===93756);
   let slots=0;
   for(const stage of ['screen','confirmation']){
    choose('stage',stage);
    for(const rank of d.ranks){
     choose('rank',rank);
     for(const arm of Object.keys(d[stage][rank])){
      choose('arm',arm);
      check(stage+' '+rank+' '+arm+' color rows',by('colors').querySelectorAll('tbody tr').length===3);
      const n=d[stage][rank][arm].counts.N;
      const games=d.games[stage].filter(g=>g.rank===rank&&g.arm===arm)
        .sort((a,b)=>a.wave-b.wave||a.color.localeCompare(b.color));
      check('scheduled games',by('game').options.length===n || (!n&&games.length===0));
      check('all game labels',games.length===n);
      for(let i=0;i<games.length;i++){
       const g=games[i];choose('game',String(i));
       const urls=Array.from(by('game-links').querySelectorAll('a'),a=>a.href);
       if(!by('game-facts').textContent.includes(' · '+g.result+' · ') ||
          !by('game-facts').textContent.includes(g.seed) ||
          urls.length!==[g.sgf,g.record].filter(Boolean).length ||
          urls.some((u,j)=>u!==new URL([g.sgf,g.record].filter(Boolean)[j],document.baseURI).href))
           throw Error('original slot '+stage+' '+rank+' '+arm+' '+g.wave+' '+g.color);
       slots++;
      }
     }
    }
   }
   check('all original slots exercised',slots===d.games.screen.length+d.games.confirmation.length);
   for(const rank of d.ranks){
    choose('screen-rank',rank);choose('screen-arm','all');
    check('rank filter '+rank,document.querySelectorAll('#screen-grid tbody tr:not([hidden])').length===d.arms.length);
   }
   choose('screen-arm',d.arms[0]);
   check('single cell filter',document.querySelectorAll('#screen-grid tbody tr:not([hidden])').length===1);
  }
 }catch(e){errors.push(String(e))}
 document.querySelector('h1').id='replay-title';
 const out=document.createElement('script');out.id='browser-check-result';out.type='application/json';
 out.textContent=JSON.stringify({status:errors.length?'failed':'passed',checks,errors});document.body.append(out);
})();
</script>
"""


def browser(page, out):
    from html import escape

    driver = Path(__file__).with_name("history16_browser.cjs")
    chrome = Path.home() / ".cache/ms-playwright/chromium-1187/chrome-linux/chrome"
    node = shutil.which("node") or str(Path.home() / ".nvm/versions/node/v24.22.3/bin/node")
    checks = []
    for path in (page, page.with_name(page.stem + "-chart.html")):
        for width, theme in ((760, "light"), (390, "dark")):
            with tempfile.TemporaryDirectory(dir=out) as directory:
                scratch = Path(directory)
                instrumented = scratch / "instrumented.html"
                base = '<head><base href="' + escape(path.as_uri(), quote=True) + '">'
                html = path.read_text().replace("<head>", base, 1)
                instrumented.write_text(html.replace("</body>", BROWSER + "</body>"))
                screenshot = out / f"{path.stem}-{width}.png"
                process = subprocess.run(
                    [node, str(driver), str(chrome), str(instrumented), str(scratch / "profile"),
                     str(width), theme, str(screenshot)],
                    capture_output=True, text=True, timeout=110, check=True)
                checks.append(dict(json.loads(process.stdout), page=path.name, width=width))
    return checks


def published_rows(summary, path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        stage, rank, arm = key = (row["stage"], row["rank"], row["arm"])
        assert key not in seen
        seen.add(key)
        cell = summary[stage][rank][arm]
        for label, n in {**cell["counts"], **cell["coverage"], "pairs": cell["pairs"]}.items():
            assert int(row[label]) == n
        for name, limits in (("score", cell["score_bounds"]), ("score_95", cell["interval"])):
            endpoints = [row[name + side] for side in ("_low", "_high")]
            if limits is None:
                assert endpoints == ["", ""]
            else:
                close(list(map(float, endpoints)), limits)
        verdict = summary["verdicts"][rank]
        assert row["confirmation_status"] == (verdict["status"] if stage == "confirmation" else "")
        assert row["confirmed_recommendation"] == str(stage == "confirmation" and verdict["recommended"] == arm)
    expected = {(stage, rank, arm) for stage in ("screen", "confirmation")
                for rank, cells in summary[stage].items() for arm in cells}
    assert seen == expected
    return len(rows)


def pinned_files(tree):
    if isinstance(tree, list):
        return sum(pinned_files(child) for child in tree)
    if not isinstance(tree, dict):
        return 0
    if {"path", "sha256"} <= tree.keys():
        assert file_hash(tree["path"]) == tree["sha256"], tree["path"]
        return 1
    return sum(pinned_files(child) for child in tree.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("page_index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--index-sha256", required=True)
    args = parser.parse_args()
    summary = read_json(args.summary, args.summary_sha256)
    index = read_json(args.page_index, args.index_sha256)
    assert index["summary"]["sha256"] == args.summary_sha256
    config = read(summary["config"])
    checks = match_evidence(summary, config)
    checks["pinned_files"] = pinned_files(index)
    checks["human_positions"] = human_evidence(summary, config)
    checks["rank_decisions"] = check_choices(summary, config)
    checks["csv_rows"] = published_rows(summary, Path(index["csv"]["path"]))
    payload, _ = read_review(index["review"])
    assert not payload["training"] and not payload["evaluations"]
    args.output.mkdir(parents=True, exist_ok=False)
    checks["browser"] = browser(Path(index["review"]["path"]).resolve(), args.output)
    checks["passed"] = all(r["status"] == "passed" and not r["console_errors"] for r in checks["browser"])
    save_json(args.output / "checks.json", checks)
    if not checks["passed"]:
        raise ValueError("Offline browser verification failed. Inspect checks.json.")
    print({k: v for k, v in checks.items() if k != "browser"})


if __name__ == "__main__":
    main()
