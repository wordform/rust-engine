# ENGINE.md: Pure-Rust Vector Engine (read this first)

## What we are building
One Rust library, written entirely by AI sessions, that powers a professional mobile vector editor (Illustrator-class). It handles vector work: paths, curves, booleans, Shape Builder, pen/pencil logic, brushes, effects, rendering, color, documents and vector file formats (SVG, PDF, PDF-compatible `.ai`).

Time is not a constraint. Correctness, robustness and determinism are.

## Not in this engine (do not build, do not stub)
- **Fonts and text:** no font parsing, glyph extraction, text shaping, bidi, line breaking, paragraph layout, OpenType features or variable fonts. An outside library does this later. The engine never reads a font file. It accepts **glyph outlines (path data) and advances** from outside and only does geometry on them (text on path, booleans, transforms).
- **Image codecs:** no JPEG or PNG encoding/decoding. Raster data enters as raw RGBA buffers. Compressed images found inside files are passed through to the host as bytes.
- **Color management:** no ICC profile parsing and no profile-based conversion. The app does this with lcms-wasm (Little CMS). The engine stores original color values (RGB, CMYK, gray, Lab, spot) and profile bytes untouched, and receives converted RGB from the host for rendering (per color, gradient stop and image). It never converts with approximate formulas or overwrites the originals.
- **UI:** no gestures, widgets or screen handling.

## Hard rules
1. **Pure Rust, zero dependencies.** `Cargo.toml` has no `[dependencies]`. Only `std`/`core`/`alloc`. No exceptions without the owner's approval.
2. **Targets:** `wasm32-unknown-unknown` (no wasm-bindgen) and native for tests. Expose a small C ABI (`#[no_mangle] pub extern "C"`) passing flat buffers (f64/u8 arrays + lengths), with matching alloc/free functions. Core logic is safe, plain Rust.
3. **`unsafe` only at the C ABI boundary**, each use with a `// SAFETY:` comment.
4. **No panics on bad input.** Return an error code or `Err`. No `unwrap()` on external data.
5. **Deterministic:** same input, same output, on every device running the WASM build. No `HashMap`/`HashSet` iteration that affects output. No threads, no time, no randomness without an explicit seed. Native and WASM math functions (sin, cos, etc.) may differ slightly, so native tests compare with tolerances.
6. **Geometry is `f64`.** Units are points. Every public function documents units, tolerance and fill rule.
7. **Robustness over cleverness.** Zero-length segments, coincident points, self-intersections, NaN/inf and huge coordinates must never crash or hang.
8. **Performance matters:** phone CPU, many thousands of objects. No allocation in inner loops; reuse `Vec`s; use indices rather than pointers.

## The key design idea: one planar map
Booleans (unite, subtract, intersect, exclude, divide, trim, merge, crop, outline, minus-back), **Shape Builder**, Live Paint, Knife, Scissors, Eraser and Blob Brush are one operation underneath: intersect curves, split them, build a planar graph (half-edge) and select faces. Build ONE excellent core (`planar.rs`) that works directly on Bezier segments and keeps each edge's origin (source path and direction), so results keep curves and attributes. Never write separate boolean code per tool.

## How sessions work
- Each session gets: this file, `src/API.md` (index of public functions), the module file(s) being changed, and the files or signatures they depend on.
- Add about 500 lines of working, tested code. Quality beats volume.
- Do not rewrite or reformat code outside the assignment. If you find a bug elsewhere, report it; do not fix it silently.
- **If something is impossible, contradictory or missing, stop and say so.** Do not work around it or guess another module's code.
- Every module file starts with a header you keep current:
  ```
  //! MODULE: <name>
  //! PURPOSE: one sentence
  //! PUBLIC API: (one line per pub fn/type with signature and units)
  //! DEPENDS ON: other modules
  //! STATUS / KNOWN LIMITS:
  //! CHANGELOG: (newest first, one line per session)
  ```
- **Every public function has tests** at the bottom of the same file (`#[cfg(test)] mod tests`), including degenerate cases. Add property tests where possible (union area = A + B - intersection; split then join returns the original curve).
- Run `cargo test` and report the real result. If you cannot run it, write **TESTS NOT RUN**. Never claim a pass you did not see.
- End each session with:
  1. **One zip file** with every file you created or changed (see "Delivery by zip")
  2. A short report: real test result, what you did, what is risky, what the next session should do
- When a file passes about 3000 lines, say so. The owner decides on splitting.

## Delivery by zip (every session)
The owner works on a phone. They upload your zip to the root of the GitHub repo, and the workflow `.github/workflows/apply-zip.yml` unzips it, commits the files, runs `cargo test` and the wasm32 build, and deletes the zip. The owner never edits files by hand.

- **Name:** `task-007.zip` (the task number, 3 digits). Later parts and fixes: `task-007-part2.zip`, `task-007-fix1.zip`.
- **Paths:** exactly as in the repo, starting at its root, with no wrapper folder: `Cargo.toml`, `ENGINE.md`, `src/lib.rs`, `src/API.md`.
- **Only new or changed files,** each one complete. A file in the zip replaces the repo file entirely. Never include a partial file, patch or diff.
- **Always include** the complete updated `src/API.md`, and `ENGINE.md` with the finished task box ticked (edit only that box).
- **To delete or rename a file:** add `DELETE.txt` at the zip root, one repo path per line.
- **Never include** `.github/`, `target/` or `Cargo.lock`. The workflow skips `.github/` and cannot change itself. If it needs a change, tell the owner and give the full file separately.
- Build the zip in your sandbox and give it as a download. Before that, list its contents and check them against what you changed.
- If you cannot create a zip, say so and stop. Do not substitute pasted code.
- If the previous task's GitHub run failed, fix that first (the owner pastes the error log). Do not start a new task.

## File layout (create each file when its phase starts)
`src/lib.rs` (module list + C ABI), `math.rs`, `path.rs`, `bezier.rs`, `intersect.rs`, `stroke.rs`, `fit.rs`, `planar.rs`, `boolean.rs`, `shapebuilder.rs`, `tools.rs`, `history.rs`, `shapes.rs`, `doc.rs`, `serial.rs`, `spatial.rs`, `raster.rs`, `color.rs`, `brush.rs`, `warp.rs`, `svg.rs`, `flate.rs`, `pdf_write.rs`, `pdf_read.rs`, `trace.rs`.

## PDF and `.ai` reading scope
Goal: bring the **vector artwork** of PDF and PDF-compatible `.ai` files into the document model.
- **In:** objects, xref tables and xref streams, object streams, FlateDecode, pages/artboards, path operators, transforms, clipping, fills, strokes, color spaces, gradients, transparency, form XObjects, optional content (layers) where present.
- **Images:** raw RGB and gray samples are converted to RGBA. Samples in CMYK, Lab or ICC-based spaces go to the host with their color space for conversion. JPEG and other compressed images are passed to the host as bytes.
- **Color:** keep original values; pass embedded ICC profiles to the host as bytes.
- **Text:** not read (no font handling). Report each skipped text object so the app can warn the user.
- **Not in scope:** Illustrator's private editing data, `.ai` files saved without PDF compatibility, encrypted files. Return a clear error.
- Unsupported features are listed in an import report, never dropped silently.

## Task list: the full engine
The owner says "Do Task N". Do only that task, **in order**. About 500 lines each, with its tests. If it does not fit, finish a working part and say what remains ("Task N, part 2"). Start a task only after the previous one passes `cargo test`. Bugs found later get their own fix session.

Upload this file, plus (from Task 2) `src/API.md`, `src/lib.rs`, the module being changed, and the modules listed under the phase heading. If another file is needed, ask for it.

### Phase 0: Foundations
- [x] **1.** `math`: Cargo.toml (no dependencies, cdylib + rlib), lib.rs, API.md, Vec2, Rect, tolerances
- [x] **2.** `math`: Affine; robust orientation predicate
- [ ] **3.** `math`: own deterministic sin, cos, atan2, pow; polynomial root solvers
- [ ] **4.** `path`: anchors, handle types, subpaths
- [ ] **5.** `path`: compound paths, fill rules, transforms, bounds
- [ ] **6.** `path`: validation, reverse, point containment

### Phase 1: Curves
Also attach: math, path
- [ ] **7.** `bezier`: eval, split, derivative, tangent, curvature
- [ ] **8.** `bezier`: exact bounds, arc length, point at length
- [ ] **9.** `bezier`: nearest point, adaptive flatten
- [ ] **10.** `bezier`: arcs and quadratics to cubics; cusps, loops, huge values
- [ ] **11.** `intersect`: line-line, line-curve
- [ ] **12.** `intersect`: curve-curve
- [ ] **13.** `intersect`: tangents and near-tangents
- [ ] **14.** `intersect`: overlapping segments
- [ ] **15.** `intersect`: self-intersections, seeded random stress tests

### Phase 2: Planar map and booleans
Also attach: math, bezier, intersect
- [ ] **16.** `planar`: gather segments, split at all intersections
- [ ] **17.** `planar`: merge near-coincident points
- [ ] **18.** `planar`: merge duplicate and overlapping edges
- [ ] **19.** `planar`: half-edge graph
- [ ] **20.** `planar`: edge ordering at points, including tangent edges
- [ ] **21.** `planar`: face loops, keeping edge sources
- [ ] **22.** `planar`: holes and nesting
- [ ] **23.** `planar`: winding numbers and fill rules
- [ ] **24.** `planar`: incremental updates and reuse of buffers
- [ ] **25.** `planar`: stress and invariant tests
- [ ] **26.** `boolean`: unite, subtract, intersect, exclude
- [ ] **27.** `boolean`: divide, trim, merge
- [ ] **28.** `boolean`: crop, outline, minus-back, compound shapes
- [ ] **29.** `boolean`: attribute transfer, sliver and stray point cleanup
- [ ] **30.** `shapebuilder`: face at point, highlight regions
- [ ] **31.** `shapebuilder`: select faces by gesture path
- [ ] **32.** `shapebuilder`: merge and delete faces, result paths
- [ ] **33.** `shapebuilder`: Live Paint regions and edges
- [ ] **34.** `shapebuilder`: gap detection and closing
- [ ] **35.** `tools`: knife
- [ ] **36.** `tools`: scissors, join, average
- [ ] **37.** `tools`: eraser
- [ ] **38.** `tools`: blob-brush merge

### Phase 3: Strokes and fitting
Also attach: math, path, bezier, intersect, planar
- [ ] **39.** `stroke`: offset curves
- [ ] **40.** `stroke`: remove offset loops
- [ ] **41.** `stroke`: caps, joins, miter limit
- [ ] **42.** `stroke`: outline stroke
- [ ] **43.** `stroke`: dashes
- [ ] **44.** `stroke`: variable width
- [ ] **45.** `stroke`: arrowheads, inside/outside alignment
- [ ] **46.** `stroke`: stress tests
- [ ] **47.** `fit`: Schneider curve fitting
- [ ] **48.** `fit`: corner detection
- [ ] **49.** `fit`: simplify
- [ ] **50.** `fit`: smooth

### Phase 4: Pen, pencil and shapes
Also attach: math, path, bezier, fit
- [ ] **51.** `tools`: pen: anchor placement and handle drag
- [ ] **52.** `tools`: pen: add, delete, convert anchors
- [ ] **53.** `tools`: direct selection and segment reshaping
- [ ] **54.** `tools`: pencil input to curves, pressure to width
- [ ] **55.** `tools`: curvature tool
- [ ] **56.** `tools`: snapping, alignment, smart guides
- [ ] **57.** `shapes`: rect, rounded and per-corner radii, ellipse
- [ ] **58.** `shapes`: polygon, star, live parameters
- [ ] **59.** `shapes`: arc, spiral, grids, flare
- [ ] **60.** `shapes`: width tool and live corners

### Phase 5: Document
Also attach: path
- [ ] **61.** `doc`: scene graph, ids, layers, groups
- [ ] **62.** `doc`: paths, compound paths, glyph-outline groups, images
- [ ] **63.** `doc`: appearance stack
- [ ] **64.** `doc`: symbols and instances
- [ ] **65.** `doc`: clipping groups, opacity masks, artboards
- [ ] **66.** `doc`: selection, align, distribute, arrange, expand
- [ ] **67.** `history`: command bus
- [ ] **68.** `history`: undo/redo and transactions
- [ ] **69.** `serial`: binary writer and reader
- [ ] **70.** `serial`: all node types
- [ ] **71.** `serial`: versions, migrations, corrupt input
- [ ] **72.** `spatial`: tree build and update
- [ ] **73.** `spatial`: touch-sized hit testing
- [ ] **74.** `lib`: C ABI: memory, errors, paths, booleans
- [ ] **75.** `lib`: C ABI: document and commands
- [ ] **76.** `lib`: C ABI: tools and hit testing

### Phase 6: Color and rendering
Also attach: math, path, bezier, doc
- [ ] **77.** `color`: color types and swatches
- [ ] **78.** `color`: spot colors, profile references, host RGB preview
- [ ] **79.** `raster`: exact-area coverage rasterizer
- [ ] **80.** `raster`: fill rules, tiles
- [ ] **81.** `raster`: solid fills, premultiplied compositing
- [ ] **82.** `raster`: stroke rendering
- [ ] **83.** `raster`: linear and radial gradients
- [ ] **84.** `raster`: freeform and mesh gradients
- [ ] **85.** `raster`: patterns
- [ ] **86.** `raster`: blend modes
- [ ] **87.** `raster`: transparency groups
- [ ] **88.** `raster`: clipping and opacity masks
- [ ] **89.** `raster`: images and sampling
- [ ] **90.** `raster`: document rendering, viewport
- [ ] **91.** `raster`: tile cache and dirty rects
- [ ] **92.** `raster`: performance pass

### Phase 7: Brushes and deformation
Also attach: math, path, bezier, stroke, doc
- [ ] **93.** `brush`: along-path deformation
- [ ] **94.** `brush`: calligraphic
- [ ] **95.** `brush`: art
- [ ] **96.** `brush`: scatter
- [ ] **97.** `brush`: pattern, including corners
- [ ] **98.** `brush`: grain
- [ ] **99.** `brush`: bristle
- [ ] **100.** `brush`: watercolor
- [ ] **101.** `warp`: envelope
- [ ] **102.** `warp`: mesh
- [ ] **103.** `warp`: puppet warp
- [ ] **104.** `warp`: twirl, pucker, bloat
- [ ] **105.** `warp`: scallop, crystallize, wrinkle
- [ ] **106.** `warp`: roughen, zigzag
- [ ] **107.** `warp`: blend
- [ ] **108.** `warp`: text on path from glyph outlines

### Phase 8: Files
Also attach: math, path, doc, color
- [ ] **109.** `svg`: XML parser
- [ ] **110.** `svg`: path data, shapes, transforms
- [ ] **111.** `svg`: styles, gradients, clipping
- [ ] **112.** `svg`: import report, malformed input
- [ ] **113.** `svg`: writer: geometry and groups
- [ ] **114.** `svg`: writer: appearance, gradients, masks
- [ ] **115.** `flate`: inflate
- [ ] **116.** `flate`: deflate
- [ ] **117.** `flate`: zlib wrappers, limits, corrupt input
- [ ] **118.** `pdf_write`: objects, xref, pages
- [ ] **119.** `pdf_write`: paths, fills, strokes, clipping
- [ ] **120.** `pdf_write`: gradients, patterns
- [ ] **121.** `pdf_write`: transparency, images
- [ ] **122.** `pdf_write`: CMYK, spot colors, ICC bytes, layers
- [ ] **123.** `pdf_read`: tokenizer and objects
- [ ] **124.** `pdf_read`: xref tables and repair
- [ ] **125.** `pdf_read`: streams and filters
- [ ] **126.** `pdf_read`: xref and object streams
- [ ] **127.** `pdf_read`: page tree, artboards, resources
- [ ] **128.** `pdf_read`: content stream paths and state
- [ ] **129.** `pdf_read`: clipping and form XObjects
- [ ] **130.** `pdf_read`: color spaces
- [ ] **131.** `pdf_read`: shadings and patterns
- [ ] **132.** `pdf_read`: transparency and layers
- [ ] **133.** `pdf_read`: images
- [ ] **134.** `pdf_read`: import report, PDF-compatible .ai handling
- [ ] **135.** `pdf_read`: malformed file hardening
- [ ] **136.** `trace`: color quantization
- [ ] **137.** `trace`: boundary extraction
- [ ] **138.** `trace`: curve fitting output
- [ ] **139.** `trace`: options and cleanup

### Phase 9: Hardening
Also attach: files involved
- [ ] **140.** `all modules`: random-input tests: curves and planar map
- [ ] **141.** `all modules`: random-input tests: file readers
- [ ] **142.** `all modules`: phone performance: geometry
- [ ] **143.** `all modules`: phone performance: rendering
- [ ] **144.** `all modules`: C ABI and API.md review
