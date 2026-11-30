# Storm Time — research experience v3

This is a separate local design preview. Nothing has been pushed or published.

## Put it in your existing project

Extract the `experience` folder into your project so the paths look like:

```
storm-time-Day 1/
  notebooks/
  site/                  (your earlier website can stay here)
  experience/
    START_PREVIEW.cmd
    serve_preview.py
    index.html
    package.json
    src/
    public/
    dist/
```

Do not copy the files into the old `site` folder. The earlier website can stay in place while you compare designs.

## Preview now — no npm installation needed

Double-click `experience/START_PREVIEW.cmd`. It serves the included production build locally and opens a browser. Keep the terminal window open.

Alternatively, with the VS Code terminal at `storm-time-Day 1`:

```powershell
cd experience
py -3 serve_preview.py
```

If your Python command is `python`, use `python serve_preview.py` instead.

**Do not double-click index.html.** This version uses JavaScript modules and needs a local server. The launcher chooses a free localhost port automatically.

## Edit with live updates in VS Code

With Node.js installed, open a terminal inside `experience`:

```powershell
npm.cmd ci
npm.cmd run dev
```

Open the localhost URL printed by Vite. `npm.cmd` also avoids the PowerShell script-execution issue that sometimes affects `npm.ps1`.

After editing, refresh the included build with:

```powershell
npm.cmd run build
```

The Python launcher always serves `dist/`; use Vite's dev URL to see source edits instantly.

## What to try

- Scroll slowly from the galaxy toward Earth. The scroll position drives the scene and camera.
- Click **Take control of Earth** to orbit and zoom. Press Escape or click Return to leave.
- Drag the solar-wind slider; particle flow and the illustrative magnetic response change.
- Switch MLP / LSTM / TCN / Physics / Stack; the conceptual animated information-flow diagram changes.
- Choose 3 / 6 / 12 hours in Results; the saved model comparison updates.
- Click **Play storm**, scrub the timeline, toggle series, or hover the real May 2024 forecast plot.
- Open **Research +** for the full Introduction, Data, Analysis, Results, Conclusion, and audit.
- Start **Video walkthrough** to move chapter by chapter with the buttons or left/right keys.
- **Motion on/off** controls scene motion. Reduced-motion system settings are respected by default; you can opt in with the button.

## Design and source files

- `src/universe.js`: Three.js galaxy, globe, aurora, particles, scroll camera, and animated Canvas fallback.
- `src/style.css`: layout, typography, colours, responsive styles.
- `src/main.js`: readers, controls, conceptual model diagrams, replay, and result comparison.
- `src/evidence.json`: copied saved forecast metrics and chart values; no synthetic results.
- `src/chapters.json`: research prose exported from the previous project content.
- `public/figures/`: original research diagrams and plots.

This preview is self-contained. It does not automatically re-import changes from the older website or notebooks. The replay is at a fixed six-hour lead even when the separate comparison switches horizons.

## Checks and limits

The production build passed. Browser checks verified the Canvas galaxy and globe, orbit-mode entry/exit, solar-wind slider, horizon controls, model selection, advancing storm playback, and five-paragraph Conclusion reader. The preview browser disables WebGL, so the Three.js renderer was built but cannot be visually certified in this environment. It automatically falls back to an animated Canvas globe and galaxy; the site should never become a static blank scene because WebGL is unavailable. Phone-specific rendering remains to be checked on a real device.

These are conceptual space visuals, not an astrophysical simulation. Research values come from the saved artifacts previously reviewed; this design work does not retrain or refit any model. The extreme-model comparison and protocol deviations remain disclosed.

## Credits

Three.js (MIT), topojson-client (ISC), world-atlas (ISC; Natural Earth geography), and Inter (SIL Open Font License, bundled via Fontsource). Dependency notices are included in `THIRD_PARTY_NOTICES.txt`. Research figures and forecast artifacts are from the Storm-Time repository. The galaxy, globe lighting, and particle choreography are procedural illustrations.

## v3 update

Replace the existing experience folder with this one (keep a backup if you edited v2). The included dist build is ready for START_PREVIEW.cmd.

New: seven Earth-orbit chapters; persistent rubric navigation; solar-wind and nanotesla primer; Dst threshold slider; explicit research questions with evidence and open issues; model-specific three-stage animated walkthroughs and design rationale; metric translator; confusion-matrix explanation; and interactive real-world perspectives. Original Introduction and Conclusion reading panels remain intact.

Validation: production build passed; desktop browser checks covered Earth chapters, reader return to orbit, LSTM step progression, and metric switching. WebGL is unavailable in the test browser, so the Canvas fallback was used. Mobile layout rules are included but not device-tested. Research outputs were not retrained or changed.

## Evidence update

Adds the supplied post-test TCN sensitivity study (18 comparisons), paired P1 test-error graphic, separate 2026 P1 evidence, qualified P2 interpretation, and a five-paragraph conclusion. No model was refit. Test contrasts, test onset AUC and completed extreme comparisons remain pending.

This deployed website reads experience/src/chapters.json. Running tools/build_site.py updates the older site directory; it does not update this experience. GitHub Actions rebuilds experience on push.
