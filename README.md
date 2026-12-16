# MandiPlan

**RESEARCH AND EDUCATION USE ONLY — NOT A MEDICAL DEVICE — NOT FOR CLINICAL
DECISION-MAKING**

A local desktop tool for planning a segmental mandibular resection and the
reconstruction plate that follows it, from a CBCT series.

A plate length taken off a panoramic radiograph is an estimate: OPG
magnification is non-uniform and site-dependent, published figures ranging from
roughly 5% to 35%. A CBCT-derived curved reformat brings linear error down to
roughly 1.3–8%. MandiPlan does the measurement-and-planning step from the CBCT,
on your own machine, in the time it takes to draw a curve — rather than through
a vendor engineering turnaround.

Rendering here is plain on purpose. Measurement is not: every number the
application shows is derived from DICOM voxel spacing in millimetres, never
from screen pixels.

## Get it

```sh
cd ~/Desktop
git clone https://github.com/sund-aie/MandiPlan.git
cd MandiPlan
```

`git clone` makes a folder named `MandiPlan` **inside** the folder you are
standing in, so after cloning you have to `cd MandiPlan` before anything else
works. Run `ls` — if you do not see `requirements.txt` and `run_mandiplan.command`
listed, you are not in the repository, and every command below will fail with
"no such file or directory".

## Run it on macOS

**The simplest way: double-click `run_mandiplan.command` in Finder.** On first
run it builds a private virtual environment beside itself, installs the
dependencies into it, and starts the application. After that it just starts.
(macOS will refuse to run a downloaded script until you right-click it and
choose Open, once.)

From a terminal, standing in the repository, use `python3` — macOS has no
command called `python`, which is what `zsh: command not found: python` means:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m mandiplan
```

To open a folder of DICOM files straight away, pass it as an argument:

```sh
python3 -m mandiplan ~/Desktop/my_cbct_folder
```

Python 3.11 or newer is required; get it from python.org if `python3 --version`
says otherwise. Everything runs on Linux and Windows too, with `python3`
or `python` as that system names it.

### If it starts but no window appears

Run the display check and note which of its three windows you actually see:

```sh
python3 tools/check_display.py
```

The 3-D view is a VTK widget inside Qt, and VTK offers two ways to embed it.
The default suits X11; macOS needs the other one, which is why MandiPlan picks
`QOpenGLWidget` there. If your machine wants the opposite, force it:

```sh
MANDIPLAN_VTK_WIDGET=QWidget python3 -m mandiplan
```

## Build a double-clickable app

Standing in the repository:

```sh
./packaging/build_macos.sh
```

This produces `dist/MandiPlan.app` and `dist/MandiPlan.dmg` (drag onto
Applications to install), with the icon in `packaging/icon.png`. The bundle is
about a gigabyte, most of it VTK, and it is **not code signed or notarised**, so
the first launch needs a right-click → Open.

The bundle was built and run on Linux to check that it collects everything it
needs; the macOS-only steps in that script — `sips`/`iconutil` for the icon,
the `.app` bundle and the disk image — have not been run here, so treat the
first macOS build as the one that proves them.

## Other commands

Run the test suite (it must pass with no skips):

```sh
pytest
```

Generate the phantom, which writes `build/phantom_dicom` for you to open in the
application:

```sh
python3 tests/make_phantom.py
```

With no patient CBCT to hand, run `tests/make_phantom.py` and open the folder
it writes. The phantom is a synthetic mandible-like arc whose geometry is known
in closed form — 78.19 mm of arc, a 12 × 18 mm elliptical cross-section — so you
can check what the application reports against what it should report.

## The plate library

Choosing a plate changes the geometry, not just a number. Every entry in
`mandiplan/data/plates/` is a real watertight solid, loaded and placed as
itself; there is no proxy shape anywhere in the viewport or in any export.

**Every plate here is one maker's product, modelled 1:1** by `tools/make_plate_assets.py`
from the drawings its maker publishes at a stated scale, or measured from the plate in hand.
None is the maker's CAD, and none claims to be: each says where its dimensions came from and
how closely they could be read, and is labelled *Modelled from the manufacturer's published
drawings* or *Measured from the plate in hand* in the interface and in every export. A range
whose drawings are not to a scale that can be checked is left out rather than guessed:
DePuy Synthes MatrixMANDIBLE's "shown actual size" drawings are each fitted to the page's
column. Measure a plate in hand to add it.

In step 5 the plate is chosen as **Brand**, then **Plate** (its shape), then
**Length** (its hole count), or found by the number on its packet: type a KLS Martin
REF such as `50-794-20-09` into **Find by REF** and press Enter. The start of one lists
the plates it could be. Plates modelled on a manufacturer's range are
listed under that brand and drawn in their own colour; their badge says where
their dimensions came from:

| brand › shape | holes | section | pitch | measured from |
| --- | --- | --- | --- | --- |
| KLS Martin LevelOne › 32 shapes, 53 plates (green): miniplates 1.0, fracture plates 1.5 and 2.0, primary reconstruction plates 2.0 and 2.5, reconstruction plates 2.7 (3.0 mm profile); straight, angled (left / right), double-angled 6 + n + 6 and contoured | as the catalogue lists | 1.0–3.0 mm profiles, round lobes and waists as drawn, threaded holes | 4.0–8.0 mm | each plate's 1:1 drawing in the LevelOne Fixation 2.0–2.7 catalogue (90-442-02-04): hole centres, and so the shape, pitch, lobe, waist and bore, measured off it; data in `tools/data/kls_levelone.json` |
| Medartis MODUS 2 › 13 plates: TriLock 1.5 straight, straight with a 12 or 18 mm bar, anatomical 3 + 6 and LC 5 + 15 (left / right), LCL 6 + 19 + 6 | 4 to 31, as the brochure lists | 1.5 mm, 6.5 mm across the lobes, 2.7 mm bore | 9.0 mm | each plate's drawing in the MODUS 2 Mandible product information (MANDIBLE2-09200001): straight plates at 1:1, anatomical at 1:2, each drawing's size checked against the length the page prints; data in `tools/data/medartis_modus2.json` |
| DePuy Synthes (plate in hand) › Angled reconstruction plate, square segments, left / right (gold) | 6 + 18, ramus limb at 54° | raised square segments 3.2 mm (caliper) on 2.5 mm bridges (estimate), 7.4 mm wide | 8.4 mm | photographs of the plate, scaled by the KLS Martin plate beside it |

None of these is the manufacturer's CAD; each is drawn from the figures its
sources give, and the remaining estimates are named there. Not modelled from the KLS
Martin catalogue: the ThreadLock TS smart 3-D preformed plates (drawn in
perspective, so a flat drawing does not give their shape), the branched
12-hole miniplates, two curved miniplates whose drawn hole count does not
match their article number, and the temporary condylar attachments. The seat
diameter of every KLS plate is estimated from its bore.

**The plate on the bench: reconstruction plate 2.7, straight, 3.0 mm profile,
REF 50-794-20-09.** Its outline, pitch (7.955 mm), holes (2.92 mm) and thickness are the
catalogue's 1:1 drawing: 158.99 mm long, 7.84 mm across a lobe, 4.89 mm at a waist.
Photographs of the plate agree with it to about ±0.15 mm, and add what a flat drawing
does not show, on every length of this shape. On the bone face, a smooth groove 2.4 mm
long runs across each bridge, 0.4 mm deep at the middle (estimated). On the outer face,
the plate is flat over a band as wide as the waist, and each lobe falls away from it to
the rim, by 0.5 mm (estimated). The 20-hole plate has **L**, **3.0** and **R** marked
over the bridges between holes 3–4, 10–11 and 17–18; the model has them too. In grade 4
titanium the model weighs 10.8 g; KLS Martin lists 0.012 kg, which may be a packed or
rounded weight. Calipers across a groove, a lobe's rim and the band, and the plate
weighed on a fine scale, would replace the two estimates.

Each is built the way real plates are: straight parallel edges with small
notches between holes (where the plate is meant to bend), rounded ends,
conical screw seats, a conical thread in the seat of locking holes (drawn as
rings at the thread pitch, not a helix), and a rounded edge break. Miniplates
are eyelets on a narrow bar. Preformed plates are curved the way they sit on
the jaw: body curvature through the plate's thickness, the gonial-angle turn
in the plate's own plane.

The faces are meshed finely (no edge along the plate longer than about a
millimetre) because a coarse face bends as flat chords cutting across the
curved plate. Every asset is checked on build and in the tests: watertight,
consistently wound outward, and genus equal to its hole count — a watertight
solid's genus counts its handles, and a through-hole is a handle.

To add a licensed exact asset, drop the mesh (STL, PLY or OBJ) and an entry
into `mandiplan/data/plates/`. An entry may only set `"exact": true` if it also
carries provenance and a licence, and a mesh whose size does not match its
metadata is refused, which catches a metre- or inch-authored file.

    python3 tools/make_plate_assets.py     # regenerate the library
    python3 tools/screenshot.py --plate    # fit one and capture it

## What bending does to the screw holes

An earlier version of this application held every screw hole perfectly
circular through bending and presented that as a feature. That was wrong. AO
Surgery Reference is explicit:

> Without bending insets, the holes become deformed during contouring of the
> plate, and precise seating of the locking screws cannot be guaranteed.

and, on preformed plates:

> The minimal intraoperative bending required in preformed plates preserves
> the optimal threaded-hole shape, resulting in a plate with increased fatigue
> life compared to standard reconstruction plates.

So MandiPlan predicts the distortion, applies it to the plate's geometry so
you can see it, and says what it means for the screw. The prediction depends
on the alloy, on where the bends fall relative to the holes, and on the kit —
which is the point. Two 12° bends in a CP-Ti Grade 4 bar:

| kit | bends **between** holes | bends **through** holes |
| --- | --- | --- |
| Three-point pliers | 0 µm, fatigue 100% | **409 µm, fatigue 7%** |
| Bending irons | 115 µm, fatigue 47% | 232 µm, fatigue 22% |
| Bar press with insets | 11 µm, fatigue 93% | 14 µm, fatigue 91% |

The pliers concentrate a bend into about five millimetres, so they are the
most precise instrument *between* holes and the most destructive *through*
one. The irons spread the bend over most of a pitch, which is gentler through
a hole but catches the neighbours even when you aim between them. The press
fits insets, and insets are what the technique is really about.

Each hole is reported as its major and minor axis, how far out of round it is
in micrometres, and a verdict: round enough for a locking screw, marginal, or
use a non-locking screw. Turn `Show holes as bending leaves them` off in the
inspector to see the catalogue's nominal circles instead.

### Materials

Each plate family declares an alloy, and the alloy decides how it behaves
under an iron. The space lattice is recorded because it is the reason:

| alloy | standard | lattice | yield | elongation | springback (overbend to hold 20° at R30) |
| --- | --- | --- | --- | --- | --- |
| Ti-6Al-4V ELI | ASTM F136 | HCP + BCC | 795 MPa | 10% | 27.0° |
| CP-Ti Grade 4 | ASTM F67 | HCP | 483 MPa | 15% | 24.1° |
| CP-Ti Grade 2 | ASTM F67 | HCP | 275 MPa | 20% | 22.2° |
| 316LVM steel | ASTM F138 | FCC | 190 MPa | 40% | 20.8° |

FCC austenite has twelve slip systems, which is why 316LVM is by far the most
forgiving to bend. Alpha titanium is HCP with few slip systems, so it work-
hardens fast and springs back. Ti-6Al-4V is alpha+beta: strongest, least
ductile, springs back hardest, cracks soonest.

These are **published standard minima and nominal handbook values, not
measurements of the plate in your hand.** A real lot is usually stronger.

### The etched marking

Real plates carry a laser mark on the outer face. MandiPlan renders it at its
true depth — **100 µm**, about the thickness of a sheet of paper. Nothing on a
titanium implant is marked at nanometre scale; a nanometre is ten thousand
times finer than the etch, below the surface roughness of the plate and far
below what any optical instrument resolves. What you can see on a real plate
is the etch, and that is what is drawn.

## Where a resection plane gets its orientation

A cut is stored as a `PlanePlacement` — an arc position along the mandible
plus three angles — and never as a world-space normal. The world plane is
re-derived from that placement every time either changes.

At arc position `s` the arch curve gives a right-handed local mandibular
frame:

| axis | meaning | how it is built |
| --- | --- | --- |
| `T` | direction of travel along the arch | unit tangent of the arch spline |
| `U` | anatomical superior reference | patient superior, parallel-transported along the curve from `s = 0` |
| `B` | buccolingual | `T x U` |

`U` is *transported*, not taken from a global axis. At each step the frame is
rotated by exactly the rotation carrying the previous tangent onto the current
one — the minimal rotation, which adds no twist. Building the up-axis from a
fixed reference instead (`T x z` and similar) degenerates wherever the curve
runs parallel to that reference, which on a mandible is the ramus; the
previous implementation refused such a curve outright.

**The default cut normal is `T`** — perpendicular to the local arch. That is
the osteotomy a saw makes held square to the bone at that point.

The three offsets are then applied to that frame, each about an axis of the
frame as already rotated: `roll` about `T`, then `yaw` about the rolled `U`,
then `tilt` about the twice-rotated `B`. Roll does not move the cut by itself
— a plane is invariant under rotation about its own normal — it chooses the
axes yaw and tilt subsequently act about.

Because the angles are stored relative to this frame, **moving a cut along the
jaw carries its obliquity with it**. Dial 20 degrees at the body, drag to the
angle, and the plane arrives still 20 degrees oblique to the arch there, with
a different world-space normal. Translation writes only `s_mm` and the
patient-axis offset; rotation writes only the angles. Which side the cut
removes is a flag on the placement, so it survives translation too.

To see it:

    python3 tools/screenshot.py --cut-sweep

That prints the normal and the obliquity at three positions and writes
`artifacts/screenshots/cut-{body,angle,ramus}-viewport.png`.

## The interface

A three-zone workspace. A compact command bar across the top carries the
identity, the workflow tools and, on the right, the view controls, undo, fit,
help and the inspector toggle. The 3-D planning viewport is the centre and
keeps most of the window. A context inspector sits on the right; it is
width-limited, resizeable, and collapses entirely with the panel button or
Ctrl+B when you want the whole window for the anatomy.

The palette is deliberately quiet. One accent blue marks the active tool and
primary actions and appears nowhere else; the viewport is a flat cool
near-white so the ivory bone reads against it without a border around the
view. Planning state is carried by hue rather than saturation — muted warm red
for the resected fragment, pale teal for the mirrored segment, sand where there
was no mirror donor, titanium grey
for the plate, amber only while a landmark is being edited.

Icons are drawn in code (`mandiplan/ui/icons.py`), so there are no image files
to ship and nothing to fetch. Design tokens live in `mandiplan/ui/theme.py`;
change a colour there and the whole application follows.

To capture the interface:

    python3 tools/screenshot.py --phantom

That writes `artifacts/screenshots/workspace.png` and, separately,
`workspace-viewport.png`. The viewport is captured through VTK because Qt
cannot read back an OpenGL surface — in the window grab the 3-D view appears
as noise, which is a screenshot artifact and not what you see on screen.


## The workflow

The planning panel is a numbered list of seven steps, one page each. A step's
header is ticked once it is done, and its tooltip says what has been achieved
or what is still missing. The toolbar carries only the tools used in every
step (navigate, measure, angle, the view directions, undo); each step's own
tool is the button on its page, and every tool is also in the *Tools* menu
with its key.

**1 · Scan and mandible.** *File → Open DICOM folder*, or *File → Open
sample scan* to try everything on the real head CBCT bundled with the
application. MandiPlan reads the voxel spacing from the header, re-orients the
volume to patient axes, and shows the matrix, voxel size and field of view in
millimetres. A series with gantry tilt, sheared slice positions, non-uniform
slice spacing or an oblique orientation is refused with an explanation rather
than loaded distorted. A scan too large to plan on in memory (a 0.25 mm head
scan is 300 million voxels) is averaged over whole blocks of voxels into a
coarser working grid, and the load says so; world coordinates stay exact.

**A CBCT stored as one multi-frame file** — the Enhanced CT format many
cone-beam scanners export, all frames and their geometry in a single file —
opens the same way. Its frames are read from disk a few at a time rather than
into memory, so a 0.2 mm scan of 850 frames (1.7 GB) is averaged into its
working grid without needing that much memory, and its per-frame positions
and orientation are checked exactly as a series of slices is.

**A folder with several series** — a CT study usually holds a scout, a dose
report, thin and thick axial reconstructions, and coronal and sagittal
reformats of them — opens the series that resolves the bone best: an axial
one (the plane the scanner acquired in; a reformat has been resampled once
already), with the finest slices, an original reconstruction before a derived
one, then the finest pixels and the longest coverage. Scouts, MIPs and
single images are never chosen. The load says which series it opened. The
reformats can hold more files than the axial series, which is why the series
with the most files is not the one taken.

**A medical CT, of the head and neck or the whole body,** opens the same
way, and **the whole scan is shown**: the slices run over all of it and the
first 3-D view is all of its bone. A CT that shows more than a head (longer
than 260 mm), or has voxels coarser than 1 mm (thick slices), also has its
jaws found on loading: the skull vault is found as the region of soft tissue
that bone encloses for several centimetres in the axial slices (the brain —
the ribs never close a ring and the pelvis only for a few slices), and the
mandible's U is searched for in the band below it, where the shoulders cannot
be mistaken for it; a neck CT that starts below the vault is searched from
its bottom up, and the lowest U that holds for a centimetre is the mandible,
not the maxilla above it. The search runs on the scan averaged over 3 mm
blocks, so a sharp (bone) kernel's noise cannot break the thin cortex of the
body into pieces. A box round the jaws is then cut from the scan at its full
resolution and resampled with cubic interpolation to cubic voxels of the
pixel size (0.5–0.75 mm). The mandible is separated and drawn from that box,
in the scan's own millimetres, while the slices keep showing the whole scan.
The bone panel lists the scan's field of view and, below it, the *Jaw box*.
A head lying turned in the scanner is found too. A CBCT is never boxed, even
one whose files call it "CT": it shows only the jaws and its voxels are fine
and cubic.

Cubic voxels alone do not make a thick-slice CT's surface smooth: a nearly
horizontal edge, such as the lower border of the mandible, sits at a
different place in each slice and nothing between them says where it runs,
so on 2 mm slices the surface steps in ledges 2 mm high. Those ledges are the
scanner's, not the bone's, so the surface of a box made from slices thicker
than its voxels is low-pass filtered with a windowed-sinc filter, which does
not shrink it. On a 2 mm head-and-neck CT that moved the surface 0.3 mm on
average and less than 0.7 mm for 95 % of it, well inside the slice spacing;
a CBCT's surface, or a CT's in fine voxels, is never smoothed.

CBCT gray values are not Hounsfield units — they depend on the scanner, the
field of view and the exposure — so there is no fixed bone threshold. The
slider is seeded from the scan's own histogram: a real head scan holds air,
soft tissue and bone, and the seed is the split between the last two (a
two-class split draws the skin), over a range that ignores metal fillings.
Move it by eye; the isosurface follows as you drag. No smoothing is applied
(but for a thick-slice CT's jaw box, above),
because a smoothed surface no longer coincides with the gray values you
thresholded. A CT's gray values are Hounsfield units, but in thick slices the
thin bone of a ramus or a condylar neck averages with the soft tissue either
side and reads low, so for a CT the seed is halfway from the soft-tissue peak
to that split, taken over the jaw box (230–360 HU on the scans tried).
*Reset to the automatic estimate* puts the slider back on the seed.

**2 · Arch curve.** Nothing to draw: once the mandible is separated (below),
the arch curve is laid along the middle of it **from one condyle to the
other** — through the body, round each angle and up each ramus, following the
condylar rather than the coronoid process — and the axial slice moves to the
body so you can see it. A cubic spline runs through points 12 mm apart on that
trace and is resampled at uniform **arc length**. Every reformat and every cut
follows this curve. *Draw my own curve* switches to the *Slices* tab: click
along the jaw on the axial slice and your first click replaces the automatic
curve; *Use the automatic curve* brings it back. Existing cuts stay where they
are on the jaw when the curve is replaced.

The panoramic is what an OPG shows: a vertical sheet standing on the curve's
footprint, unrolled flat, so the rami rise at both ends instead of being
stretched along the image. Its x-axis is arc length along that footprint in
millimetres; the curve itself, the cross-section position and each cut are
drawn on it, a cut tilted as it is. Click it to move the cross-section there.
The cross-section is always perpendicular to the curve — the familiar
buccolingual section on the body, a section across the ramus up a ramus.

The mandible is **separated from the rest of the skull** as soon as the scan
is open — you do not need to draw anything first. With the teeth in occlusion
a real scan is one connected mass of bone — mandible, maxilla and skull — and a
cutting plane, being infinite, would take a slice of all three. MandiPlan finds
the mandible itself (the lowest wide U of bone in the axial sections, open
towards the back, which the hyoid below it is too small to be), finds the bite
along it (the dark line between bright upper and lower crowns), cuts only the
tooth contacts along that line, and splits any remaining contact at the jaw
joints at its thinnest, darkest point.

The initial CT jaw search uses a 2 mm averaged view, and arch persistence
is checked at 1 mm intervals where the scan resolves them. Every height is
checked for supported head rotations before moving on to a higher U, so a
straight upper structure cannot outrank a lower tilted mandible. A jaw box
cut from fine native slices keeps the usual threshold seed; only a box
resampled from coarse slices uses the lower thin-bone seed. The palatal
outline reaches the teeth detected beyond either end of a short body curve,
independently on each side, without enclosing the full ramus search region.

The bite is searched for twice. Metal fillings and crowns throw dark and
bright streaks across the slices they lie in, and on a CT that streak band
can look more like a bite than the bite does; so an occlusal plane is fitted
robustly to the first search (the stretches it lost carry no weight — a head
lying rolled tilts that plane, and it tilts with it), and the second search
keeps within 3.5 mm of it. Along the whole tooth row, from the last molar on
one side to the last on the other, bone more than 2 mm above the bite is the
upper teeth and the maxilla, and bone more than 2 mm below it the lower teeth
(4.5 mm at the front, where the upper incisors overlap the lower ones); the
millimetres between are decided by the split, at full resolution, so a bite
height a little off costs nothing. The upper markers reach 13 mm in front of
the arch curve at the incisors, which stand forward of the mandibular body,
and 8 mm beside the molars, where the coronoid and the front of the ramus
rise; anything in the same axial piece of bone as a ramus is kept clear of
them. Streaks that pass the threshold stand off the crowns as fins and webs:
they lie only in the slices their metal lies in, while bone carries on above
or below, so whatever of the mandible near metal stops within that slab, and
is not crown-bright, is streak and is removed, and thin sheets left round
the crowns are opened away.

On a thick-slice CT the joint space is often blurred away and a ramus's thin
middle is thinner and darker than any joint, so the split is told where the
joints are: each ramus is found rising from the body behind the last tooth
and seeds the mandible up to below its notch, and its condylar and coronoid
processes are followed up slice by slice, each ramus from the top of its own
seeds, until they end or run into the skull base. Lower than any joint (20 mm
above the bite plane) a large piece of bone met on the way is the maxilla,
where a coronoid rests against it, and the process is followed through it;
no upper molar inside the arch is followed. A piece that holds bone lining the brain, or that is several times the
section of the process that reached it, is a zygomatic arch or the skull's
wall, and the trace stops there: on a CBCT whose field of view reaches the
vertex the temporal wall rises straight from the arch, and in the box worked
in it is only a thin arc in each slice. The bone lining the brain and the
spine seed the skull. Only the few millimetres round each joint are left to
decide. The same holds for a jaw without teeth, or a mouth held open, whose
condyles stand higher above the bite than a closed bite puts them. The bone
panel reports the separated mandible's volume. If a scan defeats the automatic search, draw the arch curve
and the separation follows it; *Separate again along my curve* redoes it
along your curve at any time, and the checkbox shows all bone again. *Export →
Mandible (STL)* writes the separated mandible on its own.

**Measuring, at any step.** Choose *Measure* and click two points, or *Angle* and click
three — the angle is reported at the middle point, which is how you record a
gonial angle or check a bend against the plan. In the 3-D view you get
a straight-line distance. In the panoramic view you get three numbers, labelled
for what they are: arc length along the arch curve, superior–inferior
distance, and the flattened distance between the points. The x-axis of that
view is arc length, not a straight line, and the readout says so — across a
curved mandible the two differ by several millimetres.

**3 · Cuts.** *Add cut* works straight after opening a scan: the first cut is
placed across the right body of the mandible, perpendicular to the curve, and
the second 20% of the body further on, closing a segment of about 30 mm —
the usual starting point to adjust. Drag a plane in the 3-D view to slide it
along the jaw, or set it by numbers in the panel: position along the jaw in
millimetres, obliquity (yaw about the superior axis), inclination (tilt about
the buccolingual direction), and a shift in patient axes. Dragging is quick; an osteotomy you have to describe, check or
hand over needs numbers. Bone that the current planes would
remove is tinted red as you move them. Up to two planes, which covers a
segmental resection. Two planes enclose a wedge that runs on for ever, and
with the curve running condyle to condyle a far ramus can lie in it, so the
resection is bounded along the jaw: only bone whose nearest point on the curve
lies between the cuts is resected, measured, cut away or rebuilt. *Execute cut* separates the fragment and reports the
resected segment as both arc length along the curve and straight-line distance
between the cuts, plus the fragment volume. *Mark tumour margin point* places
landmarks, and the readout gives the signed distance from each cut plane to
each of them — positive means the point is on the resected side. *Undo cut*
puts it back; Ctrl+Z undoes editing steps.

**4 · Reconstruction.** *Reconstruct from the healthy side* finds the patient's
plane of symmetry (and reports how much bone mirrors onto bone, so a patient
too asymmetric for mirroring shows it), mirrors the healthy side into the
defect, and makes it **flush**: the mirror is registered to each cut stump
separately, the two corrections are blended smoothly across the defect, and
the mirror is blended into the retained bone over 3 mm before a single surface
is built. The result is one closed piece that replaces the bone in the view —
ivory where it is the patient's own bone, pale teal where it is mirrored. The
panel reports each junction's mismatch before and after registration. A
mirror needs a nudge at a junction, not a turn: if the fit wants to turn it
more than 10° (a smooth, toothless body is nearly a tube and lets it spin),
the best shift alone is taken, and the correction is reported as how far it
moves the mirror at the junction.

Where the defect crosses the midline there is no healthy counterpart to
mirror; that part is filled from the pre-operative contour, coloured sand, and
reported, never silently merged.

If a junction still wants rounding, *Smooth the junctions* does it for you, and
*Brush on the jaw* (or key 7) gives Smooth, Fill and Carve brushes with a size
and a strength: left-drag on the jaw, right-drag to turn it. Every stroke can
be undone, *Back to computed* restores the computed surface, and the panel says
how far your edits have moved it.

**5 · Plate.** Choose the brand and the plate. That is all: it places itself.
The app runs the plate along the outer face of the jaw just above the lower
border and up the posterior border of the ramus, centres it on the resection if
there is one, and tries it each way round, which is what puts a preformed angle
plate at the jaw's angle. Unless you pick a length, it uses the shortest of that
family holding four screws each side of the resection. The plate follows the
cuts when they move.

A sign says whether the plate will do, and the same in the 3-D view:

| sign | means |
|---|---|
| green: *Applicable* | enough sound screws each side, on the bone, within what it can be bent to |
| amber: *Usable, with care* | it will work, and the sign says what to watch: three screws on a side rather than four, a bend past the plate's rating, a gap under a hole |
| red: *Not applicable* | too few screws can hold on a side, the resection runs through to the condyle, the plate is longer than the jaw or wider than the bone, its preformed shape does not suit this site, or the bend is more than twice its rating. The plate itself turns red, and a length that would work is offered |

Each hole has a coloured marker and a row in the **Screws** tab: green for a
recommended screw (the nearest four sound holes outward from each cut), grey for
a spare, amber for one to leave empty (within 5 mm of a cut, under 4 mm of bone,
or more than 35° off the bone), red for no bone at all (over the gap, or standing
off). The table gives the bone along each screw's line. It does not see the
inferior alveolar nerve or tooth roots: check each planned screw on the slices.

To place it yourself instead, open **Draw the path by hand** and click along the
outer face of the jaw; after reconstructing, across the rebuilt segment too. Only
a click adds a point: a press that turns into a drag turns the view. Drawing by
hand takes over from the automatic placement, and the sign still judges it. Pick
the bending kit you will use.

Clicks are projected onto the bone, the normal under each is fitted over the
plate's footprint rather than taken from one point of a rough surface, and the
path is a smooth curve through the clicks (a plate cannot follow a wiggle
shorter than its hole pitch). It is resampled at the screw-hole pitch, and each
interior node gets three signed angles in the plate's own frame:

| angle | what it is |
|---|---|
| in-plane bend | the contour bend in the plate's own plane, about the surface normal |
| out-of-plane bend | rotation about the binormal; positive lifts the plate off the bone |
| twist | rotation of the plate's face about the direction of travel |

The full convention is in the docstring of `mandiplan/geometry/plate.py` and is
repeated in the CSV header. Note that for a plate on the buccal surface most of
the arch curvature shows up as out-of-plane bend, since the plate's own plane
is the tangent plane of the bone.

The panel then answers the question that matters at the bench in one line:
**does this plate fit?** If a different length of the same plate spans the
plan better it offers it. The reasons sit under *Why*: how many screw holes land
on retained bone either side of the defect (three for a load-bearing plate),
whether a bridge is bent past what the alloy takes over that length (about 26°
for a 2.4 mm grade 4 plate on an 8 mm pitch), how far the bone contact is from
the planned standoff, and what the bends do to the screw holes.

The **Bench steps** tab uses the actual retained plate's change from its supplied
contour to the seated preview, with the selected kit's capabilities and pass
limits. Its positions are measured along the hole-centre polyline from **hole 1**;
the table, CSV column and each instruction name that reference. Older plans
without a fitted asset keep their explicitly labelled cut-end reference.

For example, on an 8 mm pitch plate, the bridge between holes 3 and 4 is 20 mm
from hole 1. A required 15° in-plane turn with a 10°-per-pass kit is listed as
two or more passes, followed by release and reseating on the checking form.
A twist the selected kit cannot make is marked as requiring another tool.
Any predicted springback allowance is an estimate to check after release.

**6 · Fibula graft** (optional). *Open the leg CT…*: a CT, or CT angiogram, of
the lower legs, in its own DICOM folder. Each fibula in it is found by itself,
slice by slice: in each leg the large bone is the tibia and the smaller one
beside it the fibula, followed from the ankle to the knee. With both legs in
the scan, choose the leg. Nothing of the leg's scan is moved into the jaw's but
the planned pieces, each by its own rigid transform.

The plan is made against the rebuilt jaw (the jaw as scanned, if it has not
been rebuilt) between the two cuts:

- **The course.** Section by section, where the fibula's middle has to run for
  its lower edge to lie on the jaw's lower border and its outer side on the
  jaw's outer face. *Above the lower border* raises it, for implants: up to
  about 10 mm hardly shows.
- **The pieces.** Straight pieces with their joints on the course, as few as
  keep within 2 mm of it (the most 5), none shorter than 20 mm, or as many as you
  choose. A 1 cm piece has no periosteal vessel of its own a third of the time;
  over 2 cm, seldom.
- **On the leg.** Each piece is a stretch of the fibula laid along its chord, the
  most proximal at the end of the defect the vessels leave from (by default the
  end towards the angle), the fibula's lateral side out of the jaw. No piece is
  twisted on the next, so every joint is a plain closing wedge and the vessels
  stay along one side; the panel says where they lie in the jaw, and *Turn about
  its line* or the other leg moves them. The pieces follow each other up the
  fibula from 70 mm above the tip of the lateral malleolus (Materialise keeps
  70, KLS Martin 80, the surgical atlases 50 to 60), and 60 mm is left at the
  knee, where the common peroneal nerve crosses the neck (no figure is
  published). Between a joint's two cuts at least 1.5 mm of bone is left
  everywhere, as BoneReconstructionPlanner leaves.

The table gives each piece's length, where its lower end is up the fibula, how
its two cuts lean, and the angle of its joint. *Show the leg* puts the jaw away
and shows the fibula with its cuts and pieces where they lie in the leg.

In a CT angiogram the calf's three arteries are followed by their contrast. This is
plain image processing; nothing is trained. They are named by where they lie round the two
bones:

- the anterior tibial, in front of the membrane between the bones;
- the peroneal, behind it beside the fibula;
- the posterior tibial, behind it nearer the tibia.

*Arteries from* sets the contrast threshold, 150 HU by default. In a plain CT nothing is
followed, and the panel says so. It gives where the peroneal leaves the trunk, how far it
runs from the bone, and the pedicle the plan leaves. It warns of a tibial artery that stops
short of the ankle, of stretches where an artery is not seen, and of anything followed too
dim to be contrast. Perforators are entered where the radiologist reports them and checked
against the cuts. The app follows the arteries as a guide. Tick *The radiologist has
confirmed this leg's runoff* once they have; the exported tables say whether it was ticked.

**The cutting guide.** *Make the cutting guide* builds it on the fibula as the
CT shows it, at printing resolution: a shell 0.3 mm off the bone and 3 mm thick,
wrapped 120° round the face it sits on; a slot at each end of the graft and a
window at each joint, in towers 8 mm high with 3 mm walls; holes for 2.0 mm screws
in every piece; the pieces' numbers raised on it, and a P at its proximal end.

*Saw blade* sizes the slots: each is the blade's cut, its teeth's set included, and
0.2 mm each side. The list holds blades by DePuy Synthes, Stryker, Medtronic, MicroAire,
Conmed, Aesculap and KLS Martin's ReconGuide, and Mectron's piezo inserts, each with
where its figures came from; where a maker gives only the blade's body or only its cut,
the other is taken 0.2 mm from it and said to be assumed. *A blade I have measured*
takes your own. The panel says how far the blade's body can lean in its slots.

*Guide* is one guide with every cut made in the leg, or a **harvest guide, then a
cage**: the harvest guide makes only the graft's two end cuts; the graft comes out on
its pedicle and is laid in the cage, the same shell with 1 mm more room for the muscle
cuff, towers 12 mm high, and pins through it into the graft, where the wedges are cut
on the table.

*Drill the bent plate's holes through it* puts a sleeve over each of the plate's holes
that lands on the graft, coaxial with the bent plate's hole, for the drill that plate's
system lists for its screws (KLS Martin, Medartis and DePuy Synthes, from their own
guides). The holes are drilled before any cut, so the plate goes onto the shaped graft
by holes already where the plan put them; in the cage the pins go into those holes. A
hole whose drill would pass within 1.5 mm of a cut, lean more than 50° from the guide's
face or come in outside its wrap is not drilled, and the panel and the table say which
and why. Each slot's wall on the kept piece's side lies on the planned
cut, so wherever the blade runs in it the saw takes bone that is thrown away,
never a piece. No part of it lies under the bone seen from its face, so it
lifts straight off however its towers lean, and each screw's whole path, 8 mm
into the bone, stays inside its own piece. Then its use is followed on the
bone: it is seated, lifted off, a 0.6 mm blade is run down every slot and every
screw is driven, and the panel says what was found. On the leg the tests use,
it stands 0.30 mm off the bone at its closest, lifts straight off, a blade has
0.4 mm of play in every slot, every slot reaches across the whole bone, no slot
lets the saw into a kept piece, and every screw goes into its own piece 7 mm or
more from its cuts.

*Guide sits on* the lateral face, or the anterior, as DePuy offers. Each wedge
narrows towards the outside of its bend, and a guide on the face where it
narrows has to keep the joint's two cuts apart through its own depth too, so
the pieces lie further apart on the leg. Which face takes less fibula depends
on which way the bends go: round the arch the wedges narrow to the side that
faces out of the jaw, the lateral unless the fibula is turned; where the lower
border rises towards the angle, to the front or back. The panel plans both and
says what the other face would take. Three pieces round the test arch took 118
mm with the guide lateral and 98 mm anterior; a body defect on a real jaw tried,
84 mm lateral and 91 anterior.

**7 · Export.** Every file in one place: the reconstructed jaw, the mirrored
segment alone, the resected segment, the bent plate, the bend keys, the bend
table, the bench steps, the resection summary, the jaw's own cutting guide with
its table, the fibula cutting guide with its cut list, and the fibula's pieces
where they go in the jaw. Every STL carries the attribution; every table
carries the disclaimer.

### The plate's course, and cutting off the excess

Choose a plate in **5 · Plate**: that is the whole input. With a resection planned the
plate starts at the condylar neck nearer the resection and runs on the outer face with
its edge flush with the lower border, half a millimetre above it, up the ramus along its
posterior border, across the gap, to four holes past the far cut (three if that is all
it has). What is left of the plate is
for cutting off between holes, and the sign says how many holes that is. **Holes to
keep** overrides the count, and a number set there stands until another plate is chosen.
A plate that cannot reach that far is centred on the resection, and says so; a preformed
plate is tried either way round, from any of its holes, so that its bend lands where the
jaw has one. **Course** switches to **Centred on the resection**, for the same holes each
side. With no resection the plate is simply centred on the jaw, with nothing cut off.

The neck is read from the sections along the arch curve: coming up the ramus, the place
where the bone narrows before widening into the head. The plate never lies on the head,
and one wider than the neck stops a little below it, where the bone is as wide as it.

**What the literature says, and what it does not.** The AO Surgery Reference places the
load-bearing plate at the inferior border, "flush with the inferior and posterior
borders", on the lateral surface, with at least three and preferably four screws in each
stable fragment, and advises angled plates when the zone reaches the angle. Those pages
are about fractures, not tumour resection. No source found says a plate must always run
from the condylar neck: the closest is a fracture series with a long plate up the
posterior ramus to the back of the condylar neck. The neck course is the default here
because it is the practice this app was asked to follow. Choose **Centred** for the other.

The plate is laid on the jaw as a whole, and stays on the border: the route is the jaw's
own, and only the way the plate wraps round the arch is smoothed, never where it sits on
the face. Round the angle of the jaw it turns in its own plane no faster than a quarter
less than its bridges are rated for, so there, and only there, it leaves the border, by
about 2 mm on the scans tried. It rests on any prominence it would otherwise pass through.
Holes stay exactly the plate's distance apart. Each lobe around a hole stays rigid and all
the bending is in the bridges, as on the bench, and every hole of the bent plate is where the
seating put it. Nothing in this depends on which end is hole 1: a plate counted from the other
end comes out the same. Drawing a path by hand is still there, and
takes over from all this; a drawn path is smoothed more, as clicks need.

**Slide it where you want it.** Under **Where it lies on the jaw**, choose **Along the jaw:
slide it into place** (the default) or **Draw its path on the bone by hand**.

Along the jaw, a slider moves the plate the plan placed along the same route along the lower
border, the same way round. It reads in millimetres along the bone from the midline, the
patient's right at its left end as the jaw is seen from the front, with a tick every 10 mm
from the midline and a longer one at the midline itself, and runs only as far as
the plate goes with every hole on the jaw: at either end a hole is at the end of the route,
never past it. The arrow keys and the arrow buttons beside it step half a millimetre, Page Up
and Page Down 5 mm, and **Centre on the midline** puts its middle there, or as near as it goes.
The midline is the plane of symmetry when one was found, else the middle of the jaw across.
The plate is fitted to the bone as it moves and in full, keys and all, when the slider is let
go or a moment after the last step; a run of steps is one move to **Undo**.

The plate itself can be taken hold of in the 3-D view and dragged the same way: it moves along
the jaw by as far as the mouse moves along the jaw on the screen, like the slider's handle, so
moving the mouse across the jaw does not move it and it never jumps to whatever bone is under
the cursor. Near the midline it stops on it. A click on the plate without moving does nothing,
and a drag anywhere else still turns the view. Slid or dragged, it stays where you left it
when the cuts move, the jaw changes or another plate is chosen, and the panel says so;
**Where the plan puts it** lets the plan choose once more, and **Undo** puts it back. It moves
along the jaw only: to put it higher, draw the path by hand.

**The L end on the patient's left.** A plate marked L at one end and R at the other, as
the 20-hole 2.7 reconstruction plate is, is laid with its L end on the patient's left, so
the plate in hand and the plan agree on which end is hole 1: hold it outer face up with the
marks reading the right way, and hole 1 is on your left. Only a straight, evenly spaced
plate is turned for this, since it lies exactly the same either way round. With the holes
to keep set by hand, the holes kept stay the same. Running from the condylar neck, the
plate's own end stays at the neck and the cut end past the far cut, so on the patient's
right it is the R end at the neck and the L is cut off with the excess; the written guide
then says to mark that end before cutting.

By hand, drawing starts at once: click along the outer face of the jaw. A path drawn by hand
is the operator's own and is not slid or dragged. Going back to **Along the jaw** lets the plan
place the plate again, and **Undo** brings the drawn path back. A plate longer than the route
cannot slide, and stays centred.

### Bend the plate on printed keys

The **Bending guide (STL + table + written guide)** in **7 · Export** is one small printed key for each
bend, made for this plate as cut and the bender chosen in **5 · Plate**, each with its name
raised on it: **A3** is the bridge between holes 3 and 4 in the plate's own plane, **B3**
the same bridge out of it. In-plane bends come first, as the plate's maker says.

**B keys, pressed.** With a three-point bender such as the DePuy Synthes 329.142 (a round
post on one jaw, two lobes with an arch between them on the other) a B key is a short
block that sits up in the arch. Its underside is a shallow V: the plate's own surface
over the two lobes either side of the bridge, in the finished shape with the alloy's
springback allowed for. The post is the punch, the key the die.

1. Seat the key's round pin and flattened pin in the two holes it names, from the face it says.
2. Put the key up into the bender's arch, the post under the bridge between the two holes.
3. Squeeze. The post pushes the plate up into the V, bending it at the bridge, until both
   lobes lie flat on the key. There each lobe is held between the post and the key, and
   the bridge bends no further however hard you squeeze: the angle comes from the key.
4. Let go, and go on to the next key in the order the table gives.

The key bears on the head's arch, not its lobes, so it is a solid block where the load
goes through it; the lobes stand clear of the plate throughout. Past its two faces the key
rises away steeply, so the rest of the plate, bent already or not yet, never touches it.
The second pin is flattened along the plate, so that the two holes can close up or spread
a little as the bridge between them bends without either pin binding. A twist of up to 8°
goes in the same key as that bridge's out-of-plane bend. More than a press gives is made last,
by hand with twisting irons, and checked on a **T key**: a gauge whose two faces are the
plate's lobes as they should end up, laid on rather than pressed. A bend past what DePuy
Synthes allows one bridge (more than 20° in the plate's plane or of twist, more than 30° out
of it, between two holes) is warned of, with where to spread it.

**A keys, checked.** A lobe of a plate is round about its hole, so a flat face cannot stop
an in-plane bend: the lobe turns about its hole and still touches it. A keys are flat
trays with pins for four holes, two either side of the bridge, where the planned turn puts
them. Make the bend with your in-plane bender a little at a time, and lay the plate on the
tray, bone face down, after each go: it is right when it lies flat with every pin in its
hole.

**Each key is checked before it is written.** Its press is followed in 12 steps, from the
plate as it reaches the key to the stop, and the table gives what was found: how close the
rest of the plate comes to the key and to the bender's head, how close each pin comes to
its hole's wall. On both scans tried, for three plates each, the rest of the plate stays
0.4 mm or more off the keys and 1 mm off the head, the pins 0.13 mm or more off their holes'
walls; the head has to open 4 to 5 mm. Any key failing a check is named in a warning.

**Will a key hold?** Each B key is solved for its stress by finite elements, as printed, with
3000 N on the post, a very hard one-handed squeeze: the head bearing on the key's two seats
as measured, then on one edge of them only, as a head flatter or rounder than measured would.
A printed key cracks where it is pulled apart across the fold, between its pins, so that is
the tension read; the figures carry a 1.35 allowance for the voxel mesh, which reads low.
Its resin is taken at its strength after the sterilisation chosen under **Strength of the
keys**: DentaGUIDE measured 33.3 MPa as printed, 37.5 MPa after steam at 134 °C and 48.7 MPa
at 121 °C (the heat finished its cure); a resin nobody has measured after steam is taken at
70% of its printed figure, what Loctite MED413 kept; or enter what your own test bars broke
at. A key is wanted to take three times its tension, and not to crack below 5000 N, two hands
on the handles. On the test plates in DentaGUIDE steamed at 134 °C, the keys take 2.2 to 3.5
times their tension and the first would crack at about 3.1 kN: several fall short. The table
says which, names a sterilisation and the resins in the list that would hold them all, and
otherwise asks you to squeeze each key only until the plate lies flat on it, and no harder.
The keys cannot simply be made bigger: the head's arch sets their size. The model is linear;
squeeze a printed key to breaking on the bench to know.

A plan on a real jaw turns a little at every bridge, so its turns are gathered into as few
bends as keep every hole within 0.25 mm of the plan off the bone, and within 0.8 mm along
it. The table says how close the result is, and how many keys that came to. With irons or
forceps a B key goes on the concave side instead and the plate is levered down onto it. A
template or wire kit has nothing for a key to stop and the app says so, keeping its plain
bench steps. **Rehearse the bends on the keys** in **5 · Plate** shows each step on screen
first: the plate at that step, its key, and the bender's head.

The file is ready to print: every key lies on its flat side on the bed, laid out on as many
beds as they need, with no supports. That is its lowest way up, so the quickest to print, and
the faces the plate lies on stand upright, with no stair-stepping. Print it as it is, or let
your printer's software lift the keys and add its own supports, keeping each on its side.
The folder beside it has each key alone, in the same pose.

**Print the fit test first** (`-fit-test.stl`). It has a key for a known 15° bend on this
plate, a gauge to lay on the plate after release, and a tab with pins of 0.05, 0.10 and
0.15 mm play per side. Set **Pin play** to the tightest that goes in a real hole by hand.
If the plate springs back short of the gauge, raise **Extra overbend** by what is missing.
Both are under **Fit of the keys**. Before that, colour the underside of the bender's head
with a felt-tip and squeeze the test key gently in it, with no plate: the colour should come
off on the key's two raised seats, one either side of the middle, and not on the middle or
the ends. If it does not, measure the head again. Squeeze the same way each time: how hard you squeeze at
the stop changes the springback a little, and the fit test calibrates yours.

**How hard to squeeze.** A B key's bend takes about as much force on the post as bends the
bridge right through at the alloy's flow stress (halfway between its yield and ultimate
strengths), held over the span between the two lobes' far edges: flow × waist ×
thickness² / span. For the 2.7 reconstruction plate, 4.89 mm wide and 2.6 mm thick at the
bridge's groove, that is about 1.2 kN, a firm squeeze. The table gives it for each key and
the written guide says it at the step. A key whose solved strength is less than 1.25 times
that is warned of: print it in a stronger resin, or make that bend with irons and use the key
only to check it. On the two real jaws tried, the plate's keys in DentaGUIDE steamed at
134 °C would crack at 3.1 to 5.7 kN, at least 2.6 times what their bends take.

**The written guide.** Beside the keys the export writes `<keys>-instructions.pdf`: the
keys explained in words for whoever bends the plate, with no table to decode. It has

- what to have on the bench, and every piece once, in the order it is used;
- how to hold the plate and count its holes: which face is which, which end is hole 1 and
  how the marks on the plate show it, and how the holes are counted again once it is cut;
- the plate drawn at its real size, the holes numbered as the keys count them, the part
  to cut off shaded, the keys named under the bridges they work on, and a 50 mm bar to
  check that it was printed at 100%;
- the fit test, then one box per step: the piece, its two holes, what it does to the
  plate, what to do in numbered steps, how to tell it is done, and a picture of the key
  with the plate on it at its stop, in the bender's head;
- what to do when a pin will not go in, a bend falls short or goes the wrong way, and the
  app's warnings, with the disclaimer on every page.

Its numbers are the table's; the table stays beside it for the figures. Where the app finds
the resin short of the hardest squeeze, the table lists every key's figures and the guide
says only what the hands need: squeeze until the plate lies flat, what a bend takes, what
the weakest key takes, and which resins would take a full squeeze. A twist too big for a
press key is said once, at its gauge, and the press key at that bridge says it makes the
bend only. Drawing the pictures takes a few seconds after the keys are written.

**Your bender's head** in **7 · Export** holds the measurements a key is made to. Those
of the 329.142 are estimated from one photograph, scaled by the plate engraved on the
head, so measure yours: post diameter, how far apart the lobes are, the arch's height and
radius, and how wide it opens. A key's faces and pins do not depend on them. How it sits
in the head does.

### The jaw's own cutting guide

**7 · Export → Jaw cutting guide** makes a guide for the jaw's two cuts, so that the
resection takes exactly the bone the fibula's pieces are cut to fill: it cuts at the same
planes the fibula plan's chain of pieces ends on. *The jaw's guide*, on the same page, sets
it up:

- *Saw blade* and *Slot play per side* size the slots, from the same list of blades as the
  fibula's guide.
- *Two cuts*: one piece joined by a bar standing clear of the bone removed (the default),
  one piece seated on that bone too, or a piece for each cut. Joined guides put the cuts
  nearer the plan in cadavers (0.7 mm against 2.1 mm, Weijs 2025).
- *Drill the bent plate's holes through it*: up to three of the plate's holes in each end of
  the jaw that stays, those the plan screws, nearest the cut first, through sleeves coaxial
  with the bent plate's holes. They are drilled before any cut; put back in them, the plate
  holds the jaw's ends where they were, with the fibula's pieces between them.
- *Screws per kept end*: monocortical 2.0 × 5 mm screws that hold it while cutting, off the
  plate's footprint.

Each slot's wall on the side of the jaw that stays lies on the planned cut, so the saw's kerf
comes out of the bone removed; the report says to plan the cut at the margin plus the kerf.
The slots run from under the lower border to over the top of the bone, open at the top, in
towers 10 mm over the shell. The shell sits on the jaw's outer face and runs under its lower
border, 0.3 mm off the bone (0.6 mm under the border) and 3 mm thick, and nothing of it lies
behind the bone seen the way it comes off.

*Make and check the jaw's guide* builds it at printing resolution and follows its use on the
bone: it is seated and lifted off, a blade is run down each slot, every plate hole is drilled
and every screw driven, and it is pressed on to see how far it can still slide before its
screws are in. The panel says what was found, and with a fibula plan it sets the chain's end
faces against the cuts, in millimetres and degrees. A plate hole whose drill would come
within 1.5 mm of its cut, or whose sleeve would catch on the bone as the guide comes off, is
not drilled, and the panel says which and why. The export writes one STL per piece and a
table of its cuts, drilled holes and screws, under what its check found.

On BoneReconstructionPlanner's public head CT, for 62 mm of the front of the jaw, every way
of joining it passes. It stands 0.31 to 0.38 mm off the bone at its closest and lifts
straight off. Every slot spans the jaw's whole height, and none lets the saw into the jaw
that stays. Four of the five plate holes it is to drill are drilled. The fibula's three
pieces lie end to end from cut to cut. Pressed on, it could still slide 1.6 to 3.1 mm along
that jaw before its screws are in (DECISIONS.md has the numbers and the faults that jaw
found).

### Print a jaw for a smaller printer

Select **7 · Export → Prepare mandible print kit**. Choose the separated or reconstructed
model, a printer or a custom X/Y/Z build volume (the Asiga MAX, MAX X35, PRO 4K and ULTRA are
among the printers, with their published build volumes), and:

- **Keep whole in the main part:** what is planned (the resection and the plate, with 6 mm
  to spare), the front of the jaw, the left or the right side, or nothing in particular. No
  cut goes into it. The main part lies with its outer face turned up (within 40°), so the face
  the plate goes on prints as a top surface, with no supports on it; where it cannot lie so
  on this printer, the kit says so.
- **Split for** the quickest print, or the fewest parts. A resin printer takes as long as the
  tallest part on the build is high, whatever lies beside it. The quickest print cuts the jaw
  into parts that each lie low and share builds where they fit; the fewest parts stands a
  part up if that keeps it whole. On a test jaw 108 x 80 x 60 mm on an Asiga MAX, the fewest
  is 2 parts, one standing 60 mm high, about 233 min; the quickest is 3 parts, none over
  31 mm, on 2 builds, about 162 min. A joint is counted as 10 minutes' work, so the jaw is not
  cut for less. On a small bed the split saves less: on an Asiga MAX (119 x 67 mm) a part
  holding the front of a whole adult jaw may only fit standing up, nearly as tall as the
  printer takes, and cutting the front as well only adds builds. A larger bed takes the jaw
  lying down. The time also goes with the number of layers, so a thicker layer, where your
  resin has a profile for one, saves time on any split.
- **Inside:** solid; honeycomb, an open gyroid lattice of 6 mm cells inside a 2.5 mm wall;
  or hollow, the wall alone. Both keep the joints solid (the socket and 3 mm past its floor,
  the plug and 10 mm behind its face) and have two 3 mm drain holes from each cavity, straight
  down from its lowest places as the part lies, for the resin to run out; a pocket too small
  to drain is left solid. On the test kit, hollow parts took about 55% of the resin.

The whole jaw is tried at actual size first, and kept whole if that prints quickest. If it does
not fit, or prints quicker in parts, it is cut along the arch. If the part to keep whole cannot
fit, the app says so and writes nothing.

**No supports.** Every part is exported lying on the bed in its lowest way up (or one within
1.5 mm that suits its joints better: a plug standing up, a socket not opening down), with no
supports: your printer's software adds its own, as short as it can. `build-NN.stl` are the
builds, the parts laid out on the bed together; `part-NN.stl` each part alone, in the same
pose. The time given is an estimate, at about 2.5 min per mm of height plus 5 mm for supports;
your printer's software gives the real one.

**The joint.** Parts meet on a flat face. One carries on past it as a long plug, the jaw's
own section drawn in by a wall of bone, and the other has the socket that plug fills, its
sides leaning 2° so it finds its way in. There is one way in, it cannot turn, and the
faces take what presses the parts together. The place to split, the length of the plug
(16, 12 or 9 mm), the wall (2 or 1.5 mm) and a lean of the axis of up to 14° are all
searched for the strongest joint this jaw allows, and the plug goes on the part further
from the main part. `assembly.json` records each joint's section and strength, with
that of the whole jaw beside it. A drop of glue on the faces makes the joint permanent.

A split kit includes `fit-test.stl`: this kit's most slender joint, short, in its real
section, at 0.10, 0.15 and 0.20 mm clearance (only the middle one on a bed too small for
all three), with one, two and three holes in each piece's tag. Print it first, flat on the
plate, and export again with the tightest that goes fully home by hand as **Joint
clearance**. A socket lying on its side in a part prints a little tighter than one
standing up: if in doubt take the next one up.

A real bone's surface is a hollow shell with nothing for a joint to stand in, so parts
are built from the jaw as a solid on a 0.3 mm grid, and every vertex is then put back on
the scan's own surface. `assembly.json` records how far the parts' surface lies from the
scan's. Only cavities filled to make it solid differ.

Presets are published nominal build volumes. Use **Custom** for a smaller usable bed.

### The plate catalogue is yours to correct

Each plate in the library (`mandiplan/data/plates`) says where its dimensions came
from; correct an entry from the plate you hold. Its working limits — how far a
bridge may be bent, how tight a radius the alloy takes — are derived from the
alloy's rated ductility and the bridge between two screw seats, not from any
manufacturer's rating.

`mandiplan/data/bending_kits.json` describes the instruments: the DePuy Synthes
329.142, bending irons, three-point pliers, a bar press, twisting forceps, and a template
wire, each with the head its keys are made for. Add your department's set with its own
instrument names and the steps will read the way your kit is labelled.

## Privacy

MandiPlan runs entirely on your machine. It makes no network calls, has no
analytics, no accounts and no cloud sync; `tests/test_no_network.py` fails if
any module so much as imports something that could open a connection.

**De-identify DICOM before use.** Nothing here removes patient identifiers, and
exported files carry no PHI only because they carry no header data at all.

## How it is checked

Accuracy is checked two ways.

**Against a phantom** generated from a closed-form curve — an elliptical
cross-section swept along a circular arc, with configurable anisotropic voxels,
a bone-like intensity plateau and Gaussian noise — where arc length,
cross-section axes, turn angle per node and solid volume are all known exactly.

| what is checked | tolerance | worst measured |
|---|---|---|
| panoramic arc length of the bone vs. analytic | 2% | 0.01% |
| cross-section width and height vs. known ellipse axes | 2% | 0.9% |
| measurement on 0.25 × 0.5 × 0.8 mm anisotropic voxels | 1% | 0.7% |
| in-plane bend on a constant-radius arc vs. analytic turn | 1° | 0.00001° |
| twist on a planar path | ≈0 | 0° |
| total plate length vs. analytic arc length | 2% | 0.38% |
| resected fragment volume vs. analytic wedge | 3% | 0.03% |
| mid-sagittal plane offset on a symmetric phantom | 0.6 mm | 0.06 mm |
| mirrored volume vs. the fragment it replaces | 5% | 0.02% |
| un-mirrorable span across the midline vs. analytic | 1.5 mm | 0.0 mm |
| DICOM round trip: spacing and orientation preserved | exact | exact |

**Against a real scan.** `mandiplan/data/reference/dz_cbct_jaws.npz` is a head
CBCT from the 3D Slicer sample data ("CBCT-MR Head"), which the 3D Slicer
project states was donated by the person in the images to be used without
restriction; `tools/make_reference_case.py` rebuilds it from the public file
and checks its checksum. It has everything a phantom lacks: soft tissue in the
histogram, teeth in occlusion, fillings, condyles in their fossae, asymmetry.
The tests check that the threshold lands on bone, that the separated mandible
keeps both condyles and none of the maxilla or palate, that a cut removes
mandible only, and that the reconstruction of a lateral defect is one piece
with junction steps under 0.15 mm and smaller than a plain mirror's (0.05 mm
against 0.47 mm on this scan). The same checks were run by hand on the two
dental-surgery CBCTs and the full-resolution head CBCT in the 3D Slicer
sample data, on the head-and-neck CTs in the SlicerRT test data (an RTOG
case in 3 mm slices, a head CT in 3 mm slices with and without contrast, and
an ENT phantom in 2.5 mm slices), and on a contrast-enhanced neck CT in 2 mm
slices with metal crowns: each mandible complete from one condyle to the
other, with no upper teeth and no warning.

**Against a dentate CT phantom** (`tests/make_phantom.py`, `make_dentate_ct`):
a head-and-neck CT in 2 mm slices, starting below the vault, with the teeth in
occlusion along the whole arch, condyles in their fossae and coronoids under
the zygomatic arches, the maxilla, palate, skull base and spine one piece of
bone, and the body a thin cortex round marrow. The tests open it as a study of
three series (axial, a coronal reformat with more files, a scout) and check
that the axial series is opened and shown whole, that the jaws are found
without a vault and with a sharp kernel's noise, and that the separated
mandible holds over 90 % of the mandible's bone, under 1 % of the upper teeth
and under 0.2 % of the rest of the skull, with both condyles; and again with
the head rolled 6° and a filling, with its streaks, in each first molar: both
condyles kept, and nothing of the mandible more than 2 mm off the true bone.

**Against a leg CT phantom** (`tests/make_leg_phantom.py`): one leg or both, in
Hounsfield units, each a fibula of rounded-triangle section with its head and
malleolus widened, a tibia beside it running past both ends and touching it at
the knee, soft tissue round them; leaning up to 6° and with noise. The fibula of
each leg is found on its own side, its line within 0.5 mm of the true axis and
its ends within a few millimetres of the tips, through the DICOM loader as well.
The plan's tests check the course against the jaw's known section, that chords
along an arc stray by exactly their sagitta, that no piece is shorter than
allowed, that each piece carries its stretch of fibula onto its chord, that a
joint's two ends are one plane in the jaw each leaning half the angle, that no
piece is twisted on the next, and that a joint's cuts keep apart across the bone.
The guide's tests make it at printing resolution and follow its use, on the
lateral face and the anterior, for oblique cuts and for ends leaning 77°; and
one plans the spacing without the guide's room, so that a blade catches, to
show the check finds it.

**The calf's arteries** are followed on the leg phantom with contrast in its three arteries
and in the trunk above the peroneal's origin. The tests check:

- each artery followed and named, its median distance from its true line under 0.5 mm;
- the peroneal's origin found within 10 mm;
- a plain CT told from an angiogram;
- a tibial artery that stops short warned of;
- a blocked stretch said and followed past;
- too dim a tube said;
- the pedicle measured;
- perforators checked against the cuts.

The tracer has also been run on one real CT angiogram of both legs, which found four faults
the phantom had not; see DECISIONS.md. Each now has its own test:

- a leg rest larger than a tibia, which the fibula finder took for one;
- an artery far from a long tibia's centre but near its surface;
- a branch that took over the artery it met;
- a branch joined on, across a gap, past where it starts.

**The jaw's own guide** is followed through its use on a phantom jaw, an elliptical bar
26 mm high and 11 mm thick bent round a 40 mm arc, with a plate's holes along its outer
face. The tests check:

- each slot's kept wall on its cut, cutting the whole height and open above;
- the kerf taken from the bone removed;
- screws in the jaw that stays, off the plate;
- the plate's holes in the kept ends drilled and the graft's left;
- each way of joining the cuts, a single cut, and no plate;
- the gap against the fibula's pieces;
- what it refuses to make;
- how far it can slide when pressed on: freely on a flat face and on the even phantom, and
  held by a ridge.

Guide and plate checks exercise the bent hole geometry and exported meshes.
A geometric match in software does not certify the bend made with a physical
kit or the dimensional accuracy or strength of a printed model.

`pytest` runs all of it, including end-to-end passes through the real
application: load, separate, cut, reconstruct, refine, place a plate, bend it,
plan a fibula graft from a leg CT, make and check its cutting guide, export.

## Known limitations

- **One real reference scan, not a population.** The reconstruction is the
  patient's own mirrored anatomy; where the defect crosses the midline and
  there is nothing to mirror, the gap is filled from the pre-operative contour,
  which is wrong wherever the lesion has already changed the bone. A
  statistical shape model built from many de-identified mandibles would do
  better there; it needs that data set, which this application does not ship.
- Mirroring assumes the healthy side is normal. A patient whose contralateral
  side is also diseased, previously operated, or simply asymmetric will get a
  target that is wrong in exactly the way the symmetry score warns about.
- The mandible separation needs teeth or joint contacts it can find. Heavy
  metal artefact across the bite, or a curve drawn far from the mandible, can
  leave a piece on the wrong side; the bone panel's checkbox shows all bone,
  and the separated volume is reported so a wrong split is visible. An upper
  wisdom tooth standing against the front of a ramus can stay partly with the
  mandible, and a condyle whose fossa hugs it so closely that the two merge
  at its widest, not at its top, can be handed to the skull.
- A thick-slice CT's metal artefact can leave small streak remnants on the
  crowns nearest the metal.
- The plates are modelled from their makers' drawings, not their CAD, and nothing in
  the application knows the real bending characteristics of the plate in your hand. The
  depth of the 2.7 reconstruction plate's bridge grooves and the fall of its lobes are
  estimated from photographs; the bend force for its keys depends on the first.
- The force a bend takes is a textbook estimate for a fully plastic bridge, not a
  measurement: strain hardening, the groove's real depth and how the bender's post meets
  the bridge all move it.
- The bend keys have not been printed or used with a real plate and bender, nor the
  print kit's joints printed. Each comes with a test print. The 329.142's head is
  estimated from one photograph. Each key's press check is geometry, and its strength a
  linear finite-element model on a voxel mesh, not a physical test: neither can certify the
  force, the springback, the finished bend or the strength. Which of the 329.142's heads
  makes in-plane bends is not known here.
- The plate's course from the condylar neck follows the practice this app was asked to
  follow. The literature found supports the inferior and posterior borders and the screw
  counts, for fractures, not this course as a rule for resections.
- A joint between printed parts is weaker than the bone it replaces: in a slim jaw its
  section modulus is about a fifth to a quarter of the whole jaw's there. Support the part
  being pressed on, or glue the faces.
- A print kit's time is estimated from the parts' heights alone. The printer's software
  places the supports: on the main part they go under the inner face, but on the other parts
  they may land on the outer face.
- **The fibula planning has been run on synthetic legs and on one real leg CT**: the
  one BoneReconstructionPlanner publishes as test data, read straight from its file
  rather than through the DICOM loader, and planned against a jaw from another patient.
  It found faults the synthetic legs had not (see DECISIONS.md), now fixed. The cutting
  guide has not been printed or used. Its checks are geometry on the bone as the scan
  has it: they cannot show how the guide seats on bone with its soft tissue, or how a
  blade bends.
- **The jaw's cutting guide has not been printed or used.** Besides the phantom, it has
  been made on one real jaw, BoneReconstructionPlanner's public head CT. Its checks are
  geometry on the bone as the scan shows it at the threshold, without periosteum or soft
  tissue. Pressed on that jaw it could still slide 1.6 to 3.1 mm along the arch before it
  met bone. That is of the order placed templates have been found off plan in patients, 3.1
  to 3.8 mm on average (Weijs 2016). It is its screws, put in where it sits, that hold the
  cuts. It does not trace the mandibular canal, the mental foramen or the roots.
- **The artery tracer has been run on one real CT angiogram**, besides the phantom: a
  public runoff of both legs from The Cancer Imaging Archive. It found the three arteries in
  each leg and the peroneal's origin in both. On that scan it still loses an artery where the
  artery touches bone, because contrast that touches bone at the bone threshold is taken in
  with the bone. It also loses one where the artery is dimmer than the contrast threshold.
  Either way the app says the artery is not seen there, "narrowed or blocked there, or lying
  against bone". It does
  not judge narrowing, and it cannot see perforators as fine as the voxels or finer. The
  runoff is the radiologist's to confirm.
- The fibula's lateral side is taken as the patient's, as BoneReconstructionPlanner
  takes it. A leg turned out in the scanner turns it; *Turn about its line* corrects it.
- Not planned yet: the skin paddle itself (the perforators the radiologist reports are checked
  against the fibula's cuts, but no paddle is drawn), a fibula shaped for the condyle, a
  double-barrel fibula.
- The resins in reach of an Asiga printer (DentaGUIDE) are labelled for dental
  surgical guides; a guide for a bone saw is outside that labelling.
- The automatic plate route knows the jaw's shape only. It does not see the
  inferior alveolar nerve, tooth roots or disease in the bone: it keeps low on the
  jaw for that reason, and every recommended screw is to be checked on the slices.
- The back of a condylar head too faint for the threshold is read at a lower
  level and closed over. Where the scan shows almost nothing there, its outline
  is an estimate. Check the head against the slices.
- Where upper and lower teeth interlock in thick slices beside metal, a tooth's
  root tips can go to the wrong jaw by a few millimetres.
- Two cutting planes. That covers a segmental resection but not a
  hemimandibulectomy with a condylar cut.
- Margin distances are measured to points you place by eye, not to a segmented
  lesion.
- A multi-frame (enhanced) DICOM file must be uncompressed; a compressed one is
  refused with a message asking for an uncompressed export.
- Nothing is saved between runs except what you export. There is no case file.
