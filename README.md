# pourover-sim

An interactive fluid simulation of brewing with a Hario V60, live at
<https://v60.pinroj.com>. Water pours from a
gooseneck kettle, pools in the cone, seeps through the coffee bed and drips
into the server.

## Run it

```
npm install
npm run build
```

Then open `index.html` in a browser; no server is needed. The build also
writes the whole page as one self-contained file, `dist/v60.html`.

- Press and drag in the scene to pour by hand.
- "Brew a recipe" runs a bloom and two pours: 15 g of coffee to 225 g of water.

## Two models

| | Whole dripper, 3D (default) | Round the axis, fast |
|---|---|---|
| Solves | The full cone | One half of the cross-section, assumed the same all the way round |
| Cells | 3 mm | 1.5 mm |
| Speed | About a third of real time at its fullest | Faster than real time |
| Off-centre and circling pours | Yes | No |
| Surface tension at the free surface | No | Yes |

## What is solved

Incompressible Navier–Stokes with a free surface, plus Darcy drag in the coffee
bed:

    du/dt + (u·∇)u = -∇p/ρ + ν∇²u + g - (ν/K)·u        ∇·u = 0

- **Flow:** APIC particles on a staggered grid, with a cut-cell pressure solve
  so the 60° walls are true slopes.
- **Coffee bed:** pores, capillary suction, swelling, fines that clog the
  paper, and grounds that the pour can move.
- **Heat:** water trades heat with the grounds, the dripper, the server and the
  air.
- **Brewing:** first-order extraction, faster for a finer grind and hotter
  water.

## Develop

The code is TypeScript, checked in strict mode. Node runs the tests and build
scripts straight from the `.ts` files; esbuild bundles the page.

```
npm test                # physics checks, under Node
npm run typecheck       # tsc, strict
npm run build           # writes dist/app.js, dist/v60.html (standalone) and dist/v60-embed.html
npm run dev             # rebuilds dist/app.js on every change; reload index.html
npm run deploy          # builds and deploys dist/site to Cloudflare (needs `cf auth login`)
npm run build:kernels   # recompiles rust/ into src/kernels.ts (needs Rust and its wasm32 target)
```

Needs Node 23.6 or later.

| File | What it is |
|---|---|
| `src/sim.ts` | The solver round the axis |
| `src/sim3d.ts` | The 3D solver |
| `rust/src/lib.rs` | The 3D solver's slow loops, compiled to WebAssembly |
| `src/kernels.ts` | That WebAssembly as base64, checked in, so Rust is not needed |
| `src/render.ts` | Drawing |
| `src/app.ts` | The controls |
| `scripts/` | The build scripts |

## Limits

- Strength and extraction are tuned, not measured. The default recipe lands
  near 1.4 to 1.5 % TDS and 18 to 20 % extraction. Trends are meaningful;
  absolute numbers are not.
- The bed's constants (porosity, suction, fines, erosion, heat exchange) are
  plausible round numbers.
- Gas escaping from fresh coffee is not modelled.
- Water leaves the paper only at the tip; there is no bypass through the
  filter walls.
- The 3D picture is one cut through the middle of the dripper. A small view
  from above shows the rest.
