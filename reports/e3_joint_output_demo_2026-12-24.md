# Joint output profiles in the private game

The private Tailscale game on HTTPS port 8446 uses the jointly trained
output model. The archived pilot on 8445 and the shared styles on 8444
are unchanged. Each address has its own saved games. The new game
runs locally on the browser GPU and stays unrated.

## Try two players

1. Open the 8446 game on Tailscale. Check that it says **Joint output pilot**.
   Choose Black, 6k, profile H and **Advanced → Top move**. Play Q10.
   The [browser check](../runs/e3-joint-demo-2026-12-24/review-fix/tailnet-browser.log)
   got Q16.
2. Start a new game with the same settings and profile J. Play Q10 again.
   The model replied R4. We picked this opening because the two top moves
   differ. This example checks that switching profiles works.
3. Choose Default to remove the player adjustment while keeping the
   joint network. Standard search can select a different reply. A–E
   contributed earlier games to joint training. F–J are new profiles.
   Each letter is a different history at each rank.

## Which model is served

We used the first seed in the [plan](../plan/e3_persona_input_v1.md),
20261129, at checkpoint 12. The [study](e3_persona_input_2026-12-23.md)
reports averages over three seeds. The demo plays one of them.
No new training or calibration took place. The [learning curves and
measurements](../runs/e3-persona-full-2026-12-23/review.html) include
that seed. Rank is an input. Playing strength remains unmeasured.

The [exporter](../tools/persona_joint_site.py) uses the saved eight
numbers fitted on 40 games for each of 120 profiles. It projects them
into 128 weights per profile. The browser takes the dot product of those
weights and the final features at each intersection and adds it to that
point’s score. The raw pass score and the separate KataGo lead evaluator
are independent of the profile. The saved game records the model version,
profile set, rank and letter. SGF metadata also records the checkpoint
and exported weights.

The [build record](../runs/e3-joint-demo-2026-12-24/review-fix/verified/build.json)
identifies the four static files. Anyone with access can keep the game
and its weights. No KGS names, game records, optimizer state or training
embedding table are served. The user service `kenggo-joint-output.service`
binds to `127.0.0.1:8034`. Tailscale Serve provides HTTPS with no Funnel.
[HTTPS checks](../runs/e3-joint-demo-2026-12-24/review-fix/https.log) confirmed
that all files matched and existing routes stayed intact.

## Verification for kenggo-kv3.2.6

The [browser test](../web/tests/persona.mjs) compared 150 position and
profile pairs on an RTX 3090. It used all 120 profiles, 12 defaults and
18 checks on existing positions. The maximum absolute move-score
difference from CUDA was below 0.000011. The maximum difference from
the saved lead estimates was below 0.000014. Both passed the 0.001
tolerance. The test also checked play, reloading, undo, resignation,
exclusion from rank estimates, SGF export and narrow-screen layout.
The **About levels** check confirms the joint demo describes rank as
an input and labels playing strength uncalibrated.
The [offline test](../runs/e3-joint-demo-2026-12-24/review-fix/browser-offline.log)
checked the downloaded file and resumed games against Default and H
as White. A [saved game from the earlier page](../runs/e3-joint-demo-2026-12-24/review-fix/old-save.log)
also resumed on the corrected page with the same moves and profile.

To reproduce the export locally, use the previous experiment files,
the prepared CUDA and web environments, the existing browser reference
fixtures and an unused output directory. Set `CHROME` to the installed
GPU-capable Chromium executable. From the repository root run

```bash
export PYTHONPATH="$PWD:$PWD/tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
out="$PWD/runs/e3-joint-demo-rebuild"
taskset -c 0-9 .cache/venvs/cuda/bin/python -B -m tools.persona_joint_site --directory "$out"
ORACLE="$out/oracle.json" EXAMPLE="$out/example.json" URL="file://$out/site/index.html" \
  node web/tests/persona.mjs
```

Only the `site` subdirectory is for hosting. The parent also contains
test inputs and private records. To stop just this demo, remove the
8446 Serve route with `tailscale serve --https=8446 off` and stop its
user service with `systemctl --user disable --now kenggo-joint-output.service`.
