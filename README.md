# pourover-sim

An interactive fluid simulation of brewing with a Hario V60, live at
<https://v60.pinroj.com>. Water pours from a gooseneck kettle, pools in the
cone, blooms and seeps through the coffee bed, and drips into the server.

## Run it

```
npm install
npm run build
```

Then open `index.html` in a browser; no server is needed. The build also
writes the whole page as one self-contained file, `dist/v60.html`.

- **Brew** runs a recipe: a bloom with three times the dose in water, a wait
  until 40 s, a pour to 60 % of the water, and the rest at 75 s, then the
  drawdown. The default is 15 g of coffee to 225 g of water at 93 °C.
- **Empty & pour by hand** clears the dripper; press and drag in the scene to
  pour.
- The panel sets the dose, ratio, kettle temperature, flow and pour height,
  the grind, the roast level (Nordic to dark), how many days ago the coffee was
  roasted, the pour pattern (3D only: held still or in circles) and agitation
  (stir the bloom, or, in 3D, swirl after the bloom or at the end).
- Views: liquid, speed, pressure, heat and particles. Playback speed and grid
  detail can be changed.

## Two models

| | Whole dripper, 3D (default) | Round the axis, fast |
|---|---|---|
| Solves | The full cone | One half of the cross-section, assumed the same all the way round |
| Cells (fast / balanced / fine) | 4 / 3 / 2.5 mm | 2 / 1.5 / 1.2 mm |
| Speed at balanced detail, whole brew under Node | About 0.6 × real time | About real time |
| Off-centre and circling pours, swirling | Yes | No |
| Surface tension at the free surface | No | Yes |
| Viscosity outside the bed | No | Yes |
| Server | One well-mixed pool | Solved |
| Default recipe | 1.5 % TDS, 20 % extraction | 1.3 % TDS, 17 % extraction |

## What is solved

Incompressible Navier–Stokes with a free surface, plus Darcy drag in the coffee
bed:

    du/dt + (u·∇)u = -∇p/ρ + ν∇²u + g - (ν/K)·u        ∇·u = 0

- **Flow:** APIC particles on a staggered grid, with a cut-cell pressure solve
  so the 60° walls are true slopes. The Darcy drag is implicit in the pressure
  solve, so the bed drains at Darcy's rate for any time step.
- **Coffee bed:** permeability from Kozeny–Carman as the grounds soak and
  swell; water slowed as the cube of its share of the pores; capillary suction,
  with dry grounds wetting at the Lucas–Washburn rate; fines that wash down and
  clog the paper; grounds the pour can lift, carry and drop; slopes that slump.
- **Heat:** water trades heat with the grounds, the dripper, the server and the
  air.
- **Brewing:** first-order extraction, faster for a finer grind, a darker roast
  and hotter water (Arrhenius, 25 kJ/mol).
- **Bloom gas:** fresh grounds hold CO₂, less the longer ago they were roasted
  and the finer they are ground. Wet, they give it off quickly at first and then
  ever more slowly (a Weibull release of shape ½), faster when hot. The bubbles
  fill the pores and slow the water, lift the bed into a dome, crack it where
  they force their way out, and froth on top. Some of the bed clumps into dry
  pockets that later pours wet. The first pour shakes the held bubbles loose and
  heats the grounds, so the bed bubbles again.
- **Agitation:** a spoon stirring the bloom breaks clumps, closes cracks and
  lets the gas out; swirling the dripper (3D) spins the water and levels the
  bed.

## Evidence

Where a number comes from a source, the code says so beside it. The main ones:

| What | Value in the model | Source |
|---|---|---|
| CO₂ in ground medium roast | 7 mg/g, just roasted | Wang & Lim 2014 (Food Res. Int. 61:144): 11 mg/g whole bean, 26–59 % lost grinding |
| CO₂ by roast | light ×0.5, medium to dark ×1 | Wang & Lim 2014; Smrke et al. 2018 (J. Agric. Food Chem. 66:5293): ground fine, dark gives off no more than medium |
| Shape of the gas release | Weibull, shape ½ | Wang & Lim 2014 (ground coffee, 0.46–0.53); Papadopoulou et al. 2006 (≤ 0.75 is Fickian) |
| Heat speeding the gas release | 73.6 kJ/mol | Shimoni & Labuza 2000 (J. Food Process Eng. 23:419), dry grounds, well below brewing heat |
| Bubble rising through water | 0.2 m/s | Clift, Grace & Weber 1978 (clean water; nearer 0.15 m/s in coffee) |
| Stirring the bloom | +1.2 points by 40 s, +0.9 in the cup | Barista Hustle, "Stirring Strikes Back" and "Blooming Marvellous" |
| Swirl at the end | barely changes extraction | Barista Hustle, "The Rao Spin" |
| Roast and extraction speed | mild spread, darker faster | Contested: Rao, Fuller & Grim 2020 (Foods 9:902); Liang et al. 2024 (Sci. Rep. 14:19298) |
| Water and its surface | viscosity (Vogel fit), 0.060 N/m at 93 °C | Standard tables |

The tests in `test/` check the physics that can be checked: Darcy flow through a
plug, Lucas–Washburn wetting, the Laplace pressure and Rayleigh period of a
drop, hydrostatic pools, and that water, grounds, heat, fines and gas are
conserved. The rest check trends: finer, cooler, fresher, darker, stirred,
swirled.

## Limits

- Strength and extraction are tuned, not measured. Trends are meaningful;
  absolute numbers are not. Nothing has been checked against a measured brew's
  flow curve.
- The bed's constants (porosity 0.42, permeability, swelling, suction, water
  held, fines, erosion, heat exchange) are plausible round numbers without a
  source.
- These are set by eye: how fast bubbles rise through wet grounds, how long
  froth lasts, how much the bubbles push water out and lift the bed, clumps,
  cracks, the spoon's depth and speed, and how hard the pour knocks bubbles
  loose. Nobody seems to have measured the bloom's dome; here the crust rises
  8–9 mm on 3-day-old coffee, against 10–20 mm in brewing guides.
- The model ignores CO₂ dissolving in the water and the water vapour in hot
  bubbles. The CO₂ fade with age is a plain exponential over 14 days; beans
  measured fade faster at first and slower later.
- Swirling does not change the drawdown, where real swirls can. There is no
  sorting of fines by size, and water leaves the paper only at the tip, with no
  bypass through the filter walls.
- The 3D picture is one cut through the middle of the dripper. A small view
  from above shows the rest.

## Develop

The code is TypeScript, checked in strict mode. Node runs the tests and build
scripts straight from the `.ts` files; esbuild bundles the page.

```
npm test                # physics checks, under Node (about 3 minutes)
npm run typecheck       # tsc, strict
npm run build           # writes dist/app.js, dist/v60.html (standalone), dist/v60-embed.html and dist/site
npm run dev             # rebuilds dist/app.js on every change; reload index.html
npm run deploy          # builds and deploys dist/site to Cloudflare (needs `cf auth login`)
npm run build:kernels   # recompiles rust/ into src/kernels.ts (needs Rust and its wasm32 target)
```

Needs Node 23.6 or later. Pushing to `main` typechecks, runs the tests and
deploys (`.github/workflows/deploy.yml`).

| File | What it is |
|---|---|
| `src/sim.ts` | The solver round the axis, the roast table and the recipe (`AutoBrew`) |
| `src/sim3d.ts` | The 3D solver |
| `rust/src/lib.rs` | The 3D solver's slow loops, compiled to WebAssembly |
| `src/kernels.ts` | That WebAssembly as base64, checked in, so Rust is not needed |
| `src/render.ts` | Drawing |
| `src/app.ts`, `index.html`, `src/style.css` | The page and its controls |
| `test/` | The physics checks, one file per topic |
| `scripts/` | The build scripts |
| `cloudflare.config.ts` | The Cloudflare Worker that serves the site |
