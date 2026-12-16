# Decisions

Points where the specification left room, or where the obvious implementation
would have been wrong. One line each.

## Geometry and measurement

- **CPR sampling is numpy, not `vtkImageReslice`.** Trilinear sampling of the
  volume at arbitrary world points keeps `mandiplan/geometry/` free of VTK, so
  every millimetre is unit-testable without a render context.
- **Panoramic pixel size equals the arch sampling step.** Both output axes then
  share one millimetre scale and the view is 1:1 by construction rather than by
  a conversion factor that could drift.
- **Cross-sections are a single plane**, as specified — no slab averaging along
  the tangent. Noise is visible; a quieter image would be a different image.
- **Catmull-Rom end conditions continue the local curvature** (ghost point on
  the circle through the first three seeds) instead of reflecting the chord.
  With chord reflection the tangent at the ends of the arch curve was off by
  half a seed spacing — 11° for 7 seeds — which tilts the end cross-sections
  and inflates their measured buccolingual width.
- **Otsu returns the middle of the near-optimal plateau.** When two populations
  are cleanly separated the between-class variance is flat across the whole
  empty gap, and a plain `argmax` returns the very edge of the noise floor.
- **No surface smoothing,** with one exception. A smoothed isosurface no
  longer coincides with the gray-value boundary that was thresholded, and every
  distance is taken off that surface. The exception is a medical CT's jaw box,
  interpolated from slices thicker than its voxels: its isosurface steps in
  ledges one slice high whatever the interpolation, and those are the
  scanner's, not the bone's. It is low-pass filtered with a windowed-sinc
  filter (no shrinkage), whose passband falls with the ratio of slice to voxel;
  on a 2 mm CT the surface moved 0.3 mm on average, under 0.7 mm for 95 % of
  it.

## DICOM

- **Volumes are re-oriented to axis-aligned LPS on load; anything oblique is
  refused.** Gantry tilt, sheared slice positions, non-uniform slice spacing,
  variable orientation and oblique direction cosines all raise `DicomLoadError`
  with an explanation. Resampling them silently is the failure this application
  can least afford.
- **The series that resolves the bone best is loaded** when a folder holds
  several, not the one with the most files: a CT study's coronal reformat often
  has more files than its axial series. Axial first (the acquisition plane),
  then the finest slices, an original reconstruction before a derived one, the
  finest pixels, the longest coverage; scouts and MIPs never.
- **A medical CT is kept whole; its jaws are a second, cubic volume.** The
  slices and the first 3-D view show the scan as acquired. The mandible is
  separated, drawn and planned on a box round the jaws cut from the scan at
  full resolution and resampled to cubic voxels, in the same world
  millimetres. Cropping the scan to that box instead hid most of the CT, and
  when the jaws were found in the wrong place it hid the mandible as well.

## Resection

- **"Margin distances" are signed perpendicular distances from each cut plane
  to user-placed tumour-margin points.** Lesion segmentation is out of scope,
  so there is nothing else to measure from; positive means the point lies on
  the resected side.
- **`CutPlane.normal` points into the fragment being removed.** With two planes
  the resected fragment is the intersection of the half-spaces; the retained
  bone is the union of the two outer pieces, so it is produced by clipping with
  each plane separately and appending.
- **Segment length is reported twice** — arc length along the arch curve and
  the straight line between the two cuts — because the two differ by several
  millimetres across a curved mandible and only the first is the plate length.

## Plate

- **The screw-hole pitch is arc length along the drawn path.** Consecutive
  nodes are therefore separated by a chord that is slightly shorter than the
  pitch; the table shows both the cumulative distance and the segment length.
- **Bend signs follow the right-hand rule about the named frame axis**, and the
  convention is spelled out in the `mandiplan/geometry/plate.py` docstring and
  repeated in the CSV header.
- **A buccal plate's arch curvature appears as out-of-plane bend.** That is what
  the definitions in the specification give: the plate's own plane is
  perpendicular to the surface normal, so wrapping it around the arch bends it
  about an axis lying in that plane.

## Mirror reconstruction

- **The mid-sagittal plane is searched for, not assumed.** Coordinate descent
  over one lateral offset and two tilt angles, maximising the fraction of bone
  voxels whose reflection is also bone. A full grid over the three costs twenty
  times as much and lands in the same place, because the parameters are close
  to independent once the volume is in patient axes.
- **The symmetry score is reported, not just used.** Mirroring is only as good
  as the patient's symmetry, and a case where the best plane maps 60% of the
  bone onto bone should be visible as such before anyone trusts the graft.
- **A defect crossing the midline is reported as partly un-mirrorable** rather
  than silently returning the piece that could be mirrored. For a symmetric
  arch the un-mirrorable span is exactly twice the distance from the midline to
  the nearer cut, which is what the tests check.
- **The un-mirrorable span is interpolated from the patient, not predicted from
  a population.** Cross-sections at the two ends of the gap are blended and
  swept along the arch curve. A statistical shape model would need a curated
  library of real mandibles, which cannot be assembled inside an application
  that makes no network calls and ships no patient data.
- **Profile extents are measured at the interpolated threshold crossing.**
  Counting whole samples above the threshold loses up to half a sample at each
  end, which was a 4.8% underestimate of the reconstructed volume.
- **Reflection reverses handedness**, so the mirrored surface is re-wound and
  its normals recomputed; otherwise the graft renders inside-out and its
  enclosed volume comes out negative.

## Plate catalogue and bench steps

- **The catalogue is data, not code, and every plate is a real one, modelled 1:1.**
  The owner asked for the library to match the plates in hand. Each plate is a maker's
  product, measured off drawings the maker publishes at a stated scale (KLS Martin
  LevelOne at 1:1, Medartis MODUS 2 at 1:1 and 1:2, each drawing's size checked against
  the length the page prints) or from the plate in hand, and says which. None is the
  maker's CAD, and nothing says it is. A range whose drawings cannot be scaled
  (MatrixMANDIBLE's are fitted to the page) is left out rather than guessed: an invented
  dimension presented as a maker's would be worse than none. The generic plates went.
- **`bend_warning_deg` and `min_bend_radius_mm` are working limits the user
  sets**, and are named and documented that way rather than as ratings.
- **Fit is judged on screw purchase as well as length.** A plate long enough to
  span the defect but with two holes on retained bone is refused, because the
  length alone was never the question.
- **Bench distances are measured from the plate's proximal cut end**, not from
  the first screw hole, because that is where a ruler starts.
- **Bend directions are named in patient anatomy** — anterior, superior,
  toward the patient's left — rather than in the frame conventions, so a step
  can be followed without first reading the geometry documentation.
- **A kit that cannot make a bend says so** instead of omitting the step; the
  step still states the angle and names what is needed.

## Packaging

- **`run_mandiplan.command` is the supported way in.** macOS has no `python`,
  only `python3`, and the double-click launcher removes the question entirely
  by building its own virtual environment on first run.
- **PyInstaller excludes the TLS and plotting stacks.** The application makes
  no network calls and reads no encrypted DICOM, so `cryptography`, `requests`
  and `urllib3` are dead weight — and collecting them broke the build.
- **The bundle was built and run on Linux** to prove the spec collects what it
  needs. The macOS-only steps (`sips`, `iconutil`, `BUNDLE`, `hdiutil`) are
  written but unrun here.

## Ideas taken from the commercial planners

Two of these were looked at for structure: NemoFAB's numbered wizard and IPS
CaseDesigner's ribbon plus context panel. Almost all of their content is
orthognathic — cephalometrics, occlusion, splints, soft-tissue simulation, Le
Fort I, the Arnett protocol — which the specification excludes and which a
segmental resection tool has no use for. Three things did carry over, none of
them by copying a name or a layout:

- **The work is a numbered sequence that knows where you are.** Both products
  present planning as ordered steps rather than a pile of tools. MandiPlan's
  steps are its own, and each one reports whether it is finished, what it is
  waiting for, or what to do next.
- **A cut can be set by numbers, not only by dragging.** CaseDesigner gives
  segment movement explicit millimetre and degree entry with a finish action.
  The same argument applies to an osteotomy plane: dragging is fast but not
  repeatable or communicable.
- **Angle measurement beside distance.** Both list it as a diagnostic tool and
  it was missing.

Deliberately not taken: anything orthognathic, the vendors' button names
(Spanish wizard labels for a different operation), and nerve auto-tracing,
which the specification excludes.

## Interface

- **2-D views are QPainter widgets, not VTK image viewers.** They own the
  millimetre-to-pixel mapping outright, which is what keeps a pixel-space
  measurement path from appearing, and it avoids a second render context per
  pane.
- **Arch seeds are placed in the axial view** at the currently displayed slice's
  z, which is where the specification puts them.
- **Clicks in the 3-D view are projected onto the surface** with
  `vtkCellLocator`, and the normal is interpolated barycentrically across the
  picked triangle.

## Tests

- **The suite starts Xvfb when it runs on headless Linux.** VTK's 3-D widgets
  abort the interpreter under Qt's `offscreen` platform plugin, and skipping
  the widget tests would leave the interactive half of the application
  unexercised. macOS and desktop Linux need nothing.

## One cut and two: resolved along the jaw, not by infinite planes

A plane through one side of the body also crosses the other side, and a
half-space takes or leaves the far ramus by accident. A saw cuts one place. So
near a cut the plane decides, and elsewhere the position along the arch curve
does: one cut takes the jaw from there to the far condyle, two take what lies
between. The mesh is parted by each plane everywhere, each piece assigned along
the jaw, and the walls left at the far crossings removed, so the result is closed.

## Faint condylar heads

The back of a condylar head is a thin plate over marrow and can fall below a
threshold that suits the rest of the jaw. The head alone is read at a level
between the soft tissue beside it and the threshold, both measured in the scan
(CBCT gray values are not Hounsfield units), never entering the skull's side of
the joint. The threshold stays the user's; the level moves with it.

## A plate's course is faired as a whole

Reading the bone hole by hole copies its surface texture into the plate, each
lobe at its own angle. The route is faired along its length first (course across
the bone most, height off it less, the face's turn in between), then lifted onto
any prominence it would pass through, then the holes are walked along it at the
plate's exact spacing.

## The bending guide is a key for each bend

Replaces the comb with pins, which the owner found odd and hard to use. A comb only checks
a bend after the fact: the hand decides when to stop. A key stops the bend. It is a die,
the bender's post the punch: the plate is pushed into the key's shallow V until its two
lobes lie on it, and then each lobe is held between the post and the key and the bridge
carries no more moment however hard the handles are pressed. Order is from the maker:
in-plane first, per the DePuy Synthes sternal guide for the 329.142. A printed bending form
is not new: Song et al. (J Korean Assoc Oral Maxillofac Surg 2021;47:233) printed upper and
lower supports for a press, with a rod to locate the plate. That is one case report.

The owner asked for the keys to be tested, and following each press step by step changed
the first design three ways. It bore on the head's lobes through thin ends, about 3.6 mm
under them; at a hard squeeze, 2000 N on the post, that is about 160 MPa, more than printing
resin takes, so a key now sits up in the arch and bears on it, the lobes clear of the
plate. Its ends rose only 8 degrees past its faces, so a bend over about 16 degrees ran the
fresh plate into them; they now rise at 60. And an in-plane key cannot stop a bend at all:
a lobe is round about its hole, so against a flat face it turns about the hole and still
touches it. In-plane keys are therefore trays to check on, with pins in four holes, not
press keys. The second pin of every key is flattened along the plate, as fixtures for two
holes do, so the holes can close or spread as the bridge bends without binding.

The plan's small turns are gathered, since a key per bridge per direction came to 34 keys
for an 18-hole plate. In-plane error only moves a hole along the bone, so it gets 0.8 mm;
out-of-plane error lifts the plate off it, so it gets 0.25 mm. The plate in the app is the
plan; the plate the keys make is within what the table states, and the rehearsal draws the
latter.

## The plate lies flush with the border

The owner found the plate high on the jaw. The route was right, 2 mm above the lower border,
but seating the plate faired its course across the bone over about 13 mm, which is right for
clicks and wrong for a route already on the border: it lifted the plate 2 to 5 mm in the body
and up to 11 mm across the angle of the jaw. Now the route's edge is 0.5 mm above the border,
only the wrap round the arch is faired, and the angle is rounded just enough for the plate's
in-plane bending, a quarter under its bridge's rating.

## A cut plane is a square sized to the bone

VTK draws an unclipped plane the length of its box's diagonal, about 3.5 times the box's
half-size, so a plane meant to cover the bone came out nearly twice too big. The square is
now drawn directly, upright with the jaw, centred on the outline of the bone the plane cuts
and just covering it, and redrawn as it is dragged. The widget's origin is moved to that
centre, on the same plane, and what it reports is taken back to the cut. Once a cut is
executed its planes leave the view, and nothing can move them until Undo cut.

## A plate runs from the condylar neck

The owner's practice: a long plate goes up the neck, along the inferior border on the facial
surface, to a little past the cut, its excess cut off. Asked to check, not to take this on
trust. The AO Surgery Reference supports the inferior and posterior borders, the lateral
surface, and three or preferably four screws per side, all for fractures. Nothing found says
a plate must start at the neck. So it is the default because the owner asked, the option
to centre it stays, and the README says what is and is not supported.

The neck is read rather than assumed: a section's run of bone from its lower border,
ignoring what lies past a 3 mm gap (the coronoid above the notch), is followed up the ramus
to where it narrows before the head. A height-times-breadth product finds it where height
alone would not, since the head is wider across the jaw than along it.

## The print kit is built from a solid, on a grid

A real jaw's isosurface is hollow, so a connector has nothing to stand in, and the
earlier approach of keying the mesh failed on every real scan. The surface is
filled and contoured again at 0.3 mm, then every vertex near the scan's surface is
put back on it, so the working surface loses nothing to the grid.

## Parts connect by the jaw's own section, plug in socket

Pegs of 4 and 3 mm were too small: the owner feared the jaw would break under pressure, and a
4 mm peg's section modulus of 6.3 mm3 gives about 0.4 N·m in a 60 MPa resin, about what
pressing a plate 40 mm from the joint asks for. The plug is the section itself, drawn in by a
wall, and strength is taken as the weaker of plug and wall for bending each way, not as the
plug's alone: a thin wall would only move the failure. On the slim jaws tried it comes to 27 to
50 mm3, against 150 to 190 for the whole section there: a useful step, not parity, and the
kit reports it rather than claim otherwise. An interlocking jigsaw joint was tried earlier and
dropped at the owner's request. A half-lap was considered and is weaker than this for any
section. Flat faces keep the jaw's length exact.

## No supports from the app

The kit used to come with its own rods and raft. The owner printed with it and found the
printer's own software adds supports anyway, so the app's were of no use; and that a part
filling the bed had to stand up on long supports, one taking three hours where its partner
took one. So nothing the app exports has supports: every part, key and build lies on the bed
in its lowest way up, and the printer's software adds its own.

## The jaw is split for the quickest print

A resin printer exposes a whole layer at once, so a build takes as long as its tallest part
is high, however many parts lie beside it. The time is modelled as that height, plus 5 mm for
supports, at 2.5 min per mm (a DLP printer at 50 micron layers), summed over the builds; the
printer's own software gives the real figure. For each height a part may have, from the
printer's own down to 15 mm, the jaw is split so that every part lies within it, the parts are
packed onto builds, tallest together, and the split costing least is kept, a joint counted as
10 minutes of work. "The fewest parts" tries the printer's full height only. On a test jaw too
deep for an Asiga MAX's bed, the fewest is 2 parts and about 233 min; the quickest 3 parts on 2
builds, about 162 min. On a real adult jaw on the same printer the quickest saved little over the
owner's own two parts: a part holding the front of the jaw fits that bed only standing up, and
more cuts only add builds. Letting the main part lie any way up gained nothing there, so the
face-up rule below stays. The real savings on a small bed are a larger bed or thicker layers.

The owner chooses what the main part keeps whole, the front among the choices: a case of
theirs had its surgery at the front and nothing but left or right to choose. The main part
lies with its outer face turned up, within 40 degrees, wherever the printer can take it so:
that face, where the plate goes, then prints as a top surface with no supports on it. The cost
is supports along its lower border instead, which a plate also touches; the face matters more.

Honeycomb and hollow fills save resin on a big part, not time: a resin printer takes as long
for a layer whatever is in it. The lattice is a gyroid, so its
void is one open labyrinth that drains; walls are 2.5 mm; the joints stay solid, the socket's
side to 3 mm past its floor and the plug's to 10 mm behind its face, where it is levered; each
cavity gets two 3 mm drain holes from its lowest places as the part lies, and one too small to
drain is left solid.

## The plate places itself

Choosing a plate is the whole input. The route runs just above the lower border
because that keeps screws clear of tooth roots and the nerve on any jaw, and
needs no segmentation of either, which the scans could not support. Where a course
from the neck does not apply, position is chosen by scoring, not by rules per plate:
holes balanced round the resection and least bending in the plate's own plane, which
puts a preformed plate at the angle without knowing it is an angle plate. The verdict's red is kept for what cannot
be bent or trimmed away, so it means something when it shows.

## The plate can be dragged along the jaw

The owner's case had its surgery at the front, and the automatic placement put the plate on
one side with nothing in the plan to say otherwise. Dragging moves the plate along the same
route the placement uses, so it stays at the lower border and on the bone, is re-seated as it
goes, and keeps its way round. Where it is left is kept as an arc position: it survives a cut
moved, the jaw rebuilt or another plate chosen, until **Where the plan puts it**.
A path drawn by hand is the operator's own, and a drag on it still turns the view; only a
plate the plan placed is dragged, and only after the mouse moves, so a click is still a click.

The owner then asked for a slider, so that the plate is "well positioned and not messy",
and for drawing by hand to be a plain choice rather than a closed section. Dragging had
followed the bone under the cursor, so it jumped wherever the cursor crossed a tooth, the
other side of the arch or empty space. Now a drag in the view and the slider in the panel do
the same thing: the plate moves along the route by the millimetres the hand moves along it,
measured along the bone (round the outside of the arch, not on the arch curve inside it),
from the midline. The slider's ends are where a hole reaches the end of the route; a
plate's holes are straight chords of a curving route, so the furthest start is found by
walking the chain, which also keeps a plate dragged to the end of the jaw from having its
last hole a fraction of a millimetre past it. While the plate moves, the keys wait, as for a
drag, and the full fit comes when the slider is let go or the steps stop.

## A key's strength is solved for, against its resin as sterilised

The first strength check was a beam formula, which said a key took 28 to 46 MPa. A key is a
deep, short block with a channel across its fold, where a beam formula does not hold, so each
press key is now solved by finite elements on its own voxel model: 3000 N on the post, half up
through each lobe, square to the face, the head holding the key on its two seats, then on one
edge of them, for a head not shaped as measured. A brittle resin cracks where it is pulled, so
what is read is the greatest tension at the surface across the fold, between the pins; the
corners at the pins' roots and the edges of the held patches have no finite peak in a model
like this and are left out. The mesh reads low (by about a fifth at 0.35 mm against 0.2 mm,
itself not converged), so the figures carry a 1.35 allowance. A thin lip where the channel met
a face carried a false peak of 36 MPa; the lip is rounded by 0.5 mm, as a print would be.

The resin is taken at its strength after the sterilisation it goes through, since that is how
it is used: measured where a maker has measured it (DentaGUIDE came out of steam stronger, 37.5
MPa at 134 C and 48.7 MPa at 121 C against 33.3 as printed), else 70% of its printed figure,
what Loctite MED413 kept. A key is wanted to take three times its tension at 3000 N and not to
crack below 5000 N. In DentaGUIDE at 134 C several test keys do not: they take 2.2 to 3.5
times, the first cracking at about 3.1 kN. The key cannot be made wider (the head's pocket) or
deeper (how far the head opens), so the app warns, once, naming the keys, a sterilisation and
the resins that would hold them all, and asks for a squeeze only to the stop; it does not
refuse to make them. A key squeezed to breaking on the bench is the real test.

## The rehearsal starts from a fresh plate

A plate out of the packet is straight, and each key's bend is made on a plate holding all the
bends before it, released. So the rehearsal runs the bends forward as hinges at the bridges, in the
key's own frame at each stop, and draws the plate, the key and the bender's head at that step.

## Negative slice spacing and CT padding

Both came from one real scan. A negative SpacingBetweenSlices made the reader
report a reversed stacking axis over slices in file order: an upside-down,
mirrored volume, with no error. Placement now comes from ImagePositionPatient.
The constant outside a CT's reconstructed circle counted as air and moved the
bone threshold into soft tissue; a constant below -1100, covering over 1% of the
scan, is now air. The rule needs Hounsfield-like values, and a CBCT without them
keeps its gray values untouched.


## The fibula graft follows the open planner, with the commercial defaults

The owner asked for fibula planning after a search of how others do it (the research
report, `reports/Fibula flap mandible planning.md`, is kept out of the repository with its
notes). The method is BoneReconstructionPlanner's, read from its code: straight pieces whose
ends are the jaw's planes, each joint the plane half-way between its two pieces, each piece a
stretch of fibula carried to the jaw by one rigid transform, the pieces laid up the fibula from
the ankle, each pushed up until its cuts clear the last plus 1.5 mm, and a guide of a shell 0.3
mm off the bone over 120° with slotted towers. Four things are added:

- The joints are chosen, not clicked: the chain of chords with its joints on the course that
  strays least from it, the fewest pieces within 2 mm, none under 20 mm. Raith and Modabber
  found deviation from the target line tracks surgeons' ratings; no threshold is published, so
  2 mm is the top of what a guided cut lands within. BoneReconstructionPlanner has no shortest
  piece; Fry's 1 cm pieces lacked a periosteal vessel a third of the time.
- No piece is twisted on the next. The frame is carried from piece to piece by the least
  rotation, as Leclerc's planner does, so every joint is one plain wedge and the vessels stay
  along one side. BoneReconstructionPlanner turns all its planes together instead.
- The defaults are the vendors': 70 mm kept above the lateral malleolus (Materialise; KLS Martin
  80; atlases 50 to 60), a height choice from the lower border up (KLS Martin's form), 1 to 5
  pieces automatically (their forms offer 1 to 5 and 1 to 6). The knee's 60 mm has no source;
  none publishes one.
- The guide is followed in use before it is trusted, as the bend keys are: seated, lifted off,
  a blade down every slot, every screw driven. On synthetic legs that found three faults: a
  joint's cuts kept apart across the bone but not along the slot's length past it; a window
  bounded by each cut's own measure across, shut at its ends; the two cuts' measures across
  adding to nothing, which left the guide in three parts. On a real jaw with a synthetic leg
  it found four more: the cuts kept apart round the bone's outline grown outwards, not to
  the corners of the box a tower is; screws placed by the guide's surface alone, one
  entering the wedge where a cut leant 37 degrees; the check itself following a screw from
  the wrong side of the bone; and, for an end cut leaning 77 degrees, a tower leaning over
  the bone so the guide could not be lifted off. Each has a test now. The towers' lower parts
  that caused the last also rounded the guide's inner face towards the bone where they met
  it; with nothing left under the bone seen from the guide's face, it lands at the 0.3 mm
  asked for, at its closest.

Where a joint's two cuts are too close for two slots with plastic between, the joint gets one
window whose two walls guide the blade for each cut: a flange, which Lohn's 540 test cuts found
more accurate than a closed slot. Each wedge narrows towards the outside of its bend, so a guide
on that face needs its cuts kept apart through its own depth, and costs bone. Which face that is
depends on the bends (round the arch, the lateral; up the angle, the front or back), so the face
is a setting, as DePuy offers, and the panel says what the other would take.

The bone the guide is shaped to is the scan's own surface at the threshold, as a signed distance
on a 0.25 mm grid; at the bone mesh's vertices it reads 0.01 mm on average.

On a real leg CT the cage came out in two pieces and its blade caught a wall, though every
synthetic leg had passed. Specks of soft tissue just over the threshold lay in the muscle round
the fibula, and the guide wrapped each in a bubble of its own; the bone a guide is shaped to is
now the fibula's largest connected piece. The bone surface already dropped such pieces, but only
their triangles: their points stayed, and everything that read the mesh's points, the guide's fit
among them, saw bone that was not drawn. The points now go with their triangles, wherever the app
makes a surface.

The blade caught where a window's two cuts both leant across the bone. The window's ends stood
square to the bone's axis rather than to the ways the blade comes out of its cuts, so an end
crossed a blade's path, and its walls were measured along the cuts' mean way out, which left one
cut's tower short. The ends now stand square to both ways out and the walls rise to each cut's own
tower. Past the bone's edge two leaning cuts close on each other, so the walls also stop where a
blade run up one would come within 0.25 mm of the other's wall; that costs a little height where
they lean together. Each has a test now. On that leg the cage now lifts straight off and the blade
runs the full depth of every slot, and the harvest guide and the guide made in the leg still pass.

## The plate on the bench is the catalogue's drawing, with what the photographs add

The owner asked for their plate, KLS Martin 50-794-20-09, to be in the app 1:1. It was there
already, from the catalogue's 1:1 drawing, and photographs of the plate in hand agree with that
drawing's outline, pitch and holes to about ±0.15 mm, so those stay as drawn. A flat drawing
cannot show three things the photographs do, and the model now has them. Across each bridge on
the bone face there is a smooth groove, 2.4 mm long; its depth cannot be read from a photograph
and is taken as 0.4 mm. The outer face is flat only over a band as wide as the waist, with each
lobe falling away from it towards the rim; the fall is taken as 0.5 mm. And the 20-hole plate
has L, 3.0 and R marked over the bridges between holes 3–4, 10–11 and 17–18. The groove and the
fall go on every length of this one shape, which the photographs show; the marks go on the
20-hole plate only, since the other lengths' marks were not seen. Other KLS shapes are left as
drawn. The model weighs 10.8 g in grade 4 titanium against the 0.012 kg KLS Martin lists, which
may be a packed or rounded weight; calipers on a groove and a rim would settle the two estimates.

Each KLS plate now carries its REF, the number on its packet, and can be found by it: typing
the number is how someone holding the plate would look for it.

## A plate marked L and R goes on with its L on the patient's left

The plate in hand is marked L at one end and R at the other. If the plan counted its holes from
whichever end it happened to lay first, the person bending it would have to work out which end
the plan's hole 1 is; with hole 1 always at the L end and the L on the patient's left, the
written guide can say "hold it with the L on your left" and be right every time. What KLS
Martin means by the marks is not stated in any source found, so the guide says this is the
plan's convention, not the maker's. Only a plate that is the same both ways round, straight and
evenly spaced, is turned, since only then does turning it change nothing but the numbering.

Which holes are kept when it turns depends on what holds the ends. Running from the condylar
neck, the plate's own rounded end belongs at the neck and the cut end past the far cut, so the
holes kept are counted from the stock's other end, and on a right-sided resection the L is cut
off with the excess; the guide then says to put a felt-tip dot on that end before cutting, and
that the R still on the plate shows the way round. Centred, or with the count set by hand,
nothing holds either end, so the same holes are kept and the marks they carry stay on the plate.

## How hard a bend is

A key that stops a bend is no use if the bend takes more than the key can stand. The force on
the post is estimated as for a bridge bent right through: its fully plastic moment, flow stress
× width × thickness² / 4, with the flow stress halfway between yield and ultimate for the
hardening as it bends, held over the span between the lobes' far edges, where the plate meets
the key first and lies on it until both are flat. For the 2.7 reconstruction plate, the bridge
is 4.89 mm wide and 2.6 mm thick under its groove. A key whose solved strength comes within
80% of that force is warned of by name. This is a textbook estimate for a beam with no friction;
the groove's real depth matters most to it, as the square of the thickness left.

## The bend keys come with a guide in words

The owner found the keys' table of numbers confusing and asked for written instructions:
which piece, in what order, what to do with it. The export now writes a PDF beside the keys.
Each piece appears once, as a step of its own, in the order it is used, and nothing in it
needs the table to understand: the step says the piece's name, the two holes, what it does to
the plate in words ("bends the plate 11° towards the bone face between holes 4 and 5"), what to
do in numbered steps, and how to tell it is done. Before the steps a page shows how to hold the
plate and count its holes, because every instruction after it depends on that, and draws the
plate at its real size so the plate in hand can be laid on the page and the holes read off it.
The drawing is taken from the plate model's own bone face, the loops of its boundary edges, so
it is the plate the keys were made for, and it carries a 50 mm bar to check the print scale.
Holes are numbered as the keys count them, with the whole plate's numbers in grey for the cut.

Pictures are the rehearsal's own scenes, each key with the plate on it at its stop and the
bender's head, drawn off screen by VTK. The PDF is written with Qt's own PDF writer, so nothing
new is installed. The disclaimer is on every page's footer, as on every exported table. If the
guide cannot be written the keys and their table still are, and the message says so.

## A plate comes out the same whichever end is hole 1

Turning the plate so its L lies on the patient's left showed that the same plate, counted from
the other end, was not seated in the same place: on a synthetic jaw its holes moved up to
0.35 mm and their axes 1.9°, and on a real one the verdict changed. Three steps worked from
hole 1. The route was resampled from its first point, so its last sample, and the middle the
holes are centred on, moved with the end counted from. The bone's face was read at every other
sample and the gaps filled from the sample before. And the bend laid the plate along the curve
through its holes by arc length from hole 1, so each hole fell short of its place by what the
curve is longer than the straight spans between holes, gathering to 0.3 mm at the far end of a
17-hole plate. The samples now run evenly from end to end, a gap takes the mean of the samples
either side, and the bend puts each hole on its own place, the bridges taking up the difference.
The same plate counted from either end now comes out the same to a millionth of a millimetre,
and every bent hole is where seating put it. On one real scan this moved the last hole on the
thin side of a resection from 4.07 to 3.99 mm of bone, under the 4 mm a screw is asked to have:
the drift had made that plan "usable, with care", and with the hole where it belongs it has two
screws on that side, not three.

The library's preformed and angled plates are bent to their catalogue shapes by the same code,
so regenerating it moved their holes too, up to 0.38 mm on the longest. Their hole-to-hole
spacing now matches the flat pitch to under a micron where the plate turns at its holes, and
the chord across a pitch of arc where it curves (the square-segment plate's 54° turn), where
before it fell short by up to 0.1 mm.

## The guide says what the hands need

The app's warning that a resin may not take the hardest squeeze lists every key with two
figures, a margin and a crack force, against a design squeeze and a misuse squeeze. That is
for choosing the resin, and it stays in the table and the app. Under each step the guide
already says what that bend takes and where that key would crack, so at the end it says only
what follows for the person squeezing: stop when the plate lies flat, what a bend takes, what
the weakest key takes, how hard one and two hands squeeze, and which resins would take a full
squeeze. A twist too big for a press key is made on its own gauge after the press keys, so the
press key at that bridge no longer says it twists: it says the bridge also twists, and that
the gauge does it later. Every mark on the plate keeps 0.3 mm clear of the screw seats either
side, so the drawing and the model show it between the seats, as on the plate in hand.

## One window for every picture

The guide's pictures were each drawn in a new off-screen VTK window that was finalised and
dropped. On macOS that crashed the app a moment later: Cocoa releases the window's view from
the event loop, and the view calls back into the VTK window already freed. Every picture is
now drawn in one off-screen window, made at the first picture and kept, with each picture's
renderer taken out of it when done. A test draws pictures under a running event loop in a
fresh process and checks that the app runs on.

## The arch is looked for lower in a medical CT

In a medical CT the starting threshold can sit above the cancellous bone of the jaw's body,
and in each slice the U of the jaw falls apart, so the arch was not found and the mandible
was not separated by itself. When that happens the arch is looked for once more at the lower
threshold meant for thin bone. Only where the arch lies is taken from it: the bone is still
separated at the threshold the user set.

## The calf's arteries

A surgeon's question was whether the app can find the blood vessels round the fibula, and be
trained to. The app follows the calf's three arteries in a CT angiogram of the legs by plain
image processing, and nothing is trained. No public CT angiogram of the calf has its vessels
labelled. The one model made for this job (LEAS-Net, 495 head-and-neck patients' angiograms,
Quant Imaging Med Surg 2025) has released neither code nor weights. Training one would take tens
to hundreds of labelled cases and a graphics card with 10 GB or more, and a model shipped for
surgical planning is a medical device (FDA clinical decision support, criterion 1; EU MDR rule
11). What a surgeon needs from the angiogram is findable without one.

- **Is there contrast?** Each slab of the leg, 1 mm thick, is smoothed 0.5 mm, and bright
  spots outside the bones are looked for between and behind them. A spot is brighter than a
  contrast threshold, 150 HU by default, the level a calf angiogram's bolus is triggered at
  (LEAS-Net's methods). The threshold can be moved. In a plain CT blood is about 40 HU, no
  brighter than muscle, so nothing is followed and the app says so. The public leg CT
  (BoneReconstructionPlanner's test data) is a plain CT, and at 150 HU it shows no artery. Below
  120 HU its tendons start to be followed, so anything named an artery that is dimmer than
  200 HU is warned of. An angiogram's calf arteries average 253 to 357 HU (Rubin 2001).
- **Which artery is which?** Spots are followed from slab to slab and named by where they lie
  round the two bones. The anterior tibial is in front of the membrane between them, the
  peroneal behind it beside the fibula, and the posterior tibial behind it nearer the tibia.
- **Where does the peroneal start?** The peroneal artery's origin is put where it and the
  posterior tibial are last seen apart. Above it is the trunk, given to the posterior tibial.
  On the phantom it is found within 10 mm. CT angiography itself puts the origin 6 mm from where
  surgery finds it, 5.5 against 6.1 cm below the head (Garvey 2012).
- **Is the foot fed by the peroneal?** A tibial artery not followed to within 50 mm of the
  ankle is warned of. Where one is thin or absent the peroneal may feed that side of the foot,
  in 5.2% of legs (Abou-Foul & Borumandi 2016). Angiography changed the flap chosen in 20.1% of
  patients, pooled over 16 low-quality studies (Alolabi 2019). The app does not decide the runoff: the user ticks that the radiologist has confirmed
  it, and the exported tables say whether they did.
- **How long is the pedicle?** It is the peroneal artery from its origin down to the graft's
  top cut, measured along the artery. No source gives a formula; this is the working model, and
  more is gained by freeing the vessels from bone below that.
- **Where are the perforators?** They are mostly as fine as a CT's voxels or finer, and no
  published method finds calf perforators by itself against surgery. They are entered where
  the radiologist reports them, in mm below the fibula's head. Each is checked against the
  plan's cuts, within ±10 mm by default: CT angiography puts them 3 mm (the median, Ettinger
  2022) to 8.7 mm (the mean, Garvey 2012) from where surgery finds them. A perforator in the
  bone taken out between pieces is warned of too.
- **The nerve.** CT does not show the common peroneal nerve. It crosses the fibula's neck 2 to
  4.5 cm below the head (Ducic 2013), which the 60 mm kept at the knee clears.

Where the peroneal artery is followed, the side of the pieces the vessels lie on in the jaw is
taken from it, not from the anatomy's usual place. Each slab is read with SimpleITK filters on
one thread: the slabs are small, and an app short of memory may be refused threads.

### On a real angiogram

The tracer was first built on the phantom. It was then run on a public CT angiogram of both
legs from The Cancer Imaging Archive (case TCGA-DD-A4NF, series "AP Runoff 1.0 B31f", CC BY 3.0).
The series has 1338 slices at 0.79 × 0.79 × 1.0 mm, which the app works on at 1.58 mm. That run
found four faults the phantom had not:

- **A leg rest was taken for the tibia.** Under the legs, from 95 mm above the ankle down,
  lay a rest as bright as bone at the threshold, 2281 to 2627 mm² in section. It was nearer
  the right leg than the left, and larger than the right tibia, so the finder took it for
  that tibia. No fibula lay beside it, so the right fibula was lost 100 mm above its tip, at
  231 mm of its 331. Every height up that leg was then measured from the wrong place. Now
  the run is carried on past its ends by following the tibia from slice to slice, instead of
  taking the largest piece on the leg's side. Both fibulae are now found whole, 331 mm each.
- **The posterior tibial was looked for too near the line between the bones.** From 4 to
  8 cm above the left ankle it ran behind the tibia's inner side. There it lay 35 to 37 mm from
  the tibia's centre, beyond the 35 mm searched, but only 21 to 23 mm from the tibia's
  surface, no further out than higher up the leg. It was lost for 42 mm, and the app warned, wrongly,
  that the sole of the foot might be fed by the peroneal. Spots are now also looked for
  within 25 mm of either bone's surface. That artery is now followed from the ankle to the
  knee.
- **A branch took over the posterior tibial.** On the right, a branch met that artery from
  inside, and for one slab the two were one spot, off the artery's line. Above it, the
  artery's next spot was nearer where the branch had been heading (1.8 mm) than where the
  artery had (2.1 mm). The branch's run took it, and the artery's run ended 34 mm below the
  peroneal's origin, so the origin was not found. Now a run already followed as far as an
  artery is taken for (40 mm) keeps its spot against a newer one heading for it. The origin
  is now found 70 mm below the head on the right and 66 mm on the left.
- **A branch was joined on past where it starts.** Followed up the right leg, the anterior
  tibial curves back into the popliteal artery it branches from, 39 mm below the fibula's
  head, and its spot is lost in that artery's. The tracer joined it across 31 mm to a short
  stretch of another vessel near the fibula's head. It then warned that the artery was not
  seen for 32 mm there, narrowed or blocked. A run whose course runs into another artery
  that goes on past it now ends there, and is not joined across a gap. On the right the
  anterior tibial now ends 292 mm up, with no gap.

Each fault has its own test: a phantom with a leg rest, a tibia whose section is long, the
two arteries' spots as the angiogram gave them, and a branch's course running into its
artery.

Two warnings remain on that scan, and the slices bear them out:

- **The anterior tibial is not seen in the lowest 88 mm of the right leg and 80 mm of the
  left.** Slices through those stretches show no contrast in front of the membrane, on either leg. The
  app warns that the peroneal may feed the top of the foot, as it should; the runoff is the
  radiologist's to confirm.
- **The left peroneal is not seen for 12 mm, 231 to 243 mm up, and for 8 mm, 62 to 70 mm
  up.** In the first stretch it lies against the fibula, and contrast touching bone at the
  bone threshold is taken in with the bone. In the second it lies a few millimetres from the
  bone but is dimmer than the 150 HU threshold. Just below, near where it is last seen, it
  peaks at only 151 to 167 HU. The warning names both causes, narrowing and lying against
  bone, and says to look at the scan.

Both fibulae were found in 2 s, and each leg's arteries in 1 s.

## The jaw's own cutting guide

A surgeon asked for a guide for the mandible, so that the resection takes exactly the bone the
fibula's pieces are cut to replace. The guide cuts the jaw at the resection's planes, the
same planes the fibula plan's chain of pieces ends on. Before any cut, it also drills the
bent plate's holes in the two ends of the jaw that stay. Put back in those holes, the plate
holds the jaw's ends where they were, with the pieces between them. With a fibula plan, its
check sets the chain's end faces against the cuts, in millimetres and degrees.

- **Where the kerf falls.** Each slot's wall on the kept side lies on the planned cut, so
  the blade's kerf comes out of the bone removed. The removed bone's cut face then lies one
  kerf nearer the lesion, and the report says to plan the cut at the margin plus the kerf.
  No paper says where its kerf falls; this is the planner's own inference. The teeth's set,
  0.1 mm each side for the default blade, still takes from the kept end, as on the fibula
  guide.
- **The slot.** It runs from 1.5 mm under the lower border to 1.5 mm over the top of the
  bone, and is open at the top. Brouwer de Koning 2021 sawed above a slot that stopped short.
  Its walls are 3 mm thick and stand 10 mm over the shell, some 13 mm of guide; 15 mm held a
  blade to about a degree in Kwan 2023's bench cuts. The lean each slot allows,
  atan(room / depth), is reported per cut, with where the cut can come out of the far
  cortex.
- **The seat.** The shell is 3 mm thick and stands 0.3 mm off the bone, as BRP's does. Under
  the lower border it stands 0.6 mm off, because rigid guides have been found sitting off the
  inferior cortex (McKay 2026). It covers the jaw's outer half and runs round under the
  border, and lifts straight off outwards: nothing of it lies behind the bone seen from that
  way. It is 14 mm high, or as high as the plate's sleeves need, and stops 3 mm short of the
  top of the bone. The seat's area is reported, since it is periosteum that must be lifted.
- **One piece or two.** By default the two cuts' guides are one piece, joined by a bar
  standing 3 mm off the bone taken out, so nothing presses on it. They can instead be seated
  on that bone, or made as two pieces with a warning: joined guides landed 0.7 mm from plan
  in cadavers, against 2.1 mm for separate pieces (Weijs 2025).
- **The plate's holes.** In each kept end, up to three holes are drilled through sleeves:
  those the plan screws, nearest the cut first. A hole whose drill would come within 1.5 mm
  of its cut is refused. Holes further along are drilled through the plate once it is on;
  holes over the bone taken out are the graft's, and the fibula guide drills those.
- **Screws.** Two monocortical 2.0 × 5 mm screws in 2.2 mm holes hold each kept end. They
  sit off the plate's footprint (Asensio-Salazar 2024), as near the lower border as there is
  room. On the phantom, a plate 7 mm over the border left no room below it, so the screws go
  over the plate on a raised strip of shell. A kept end with no room is held by drill bits
  left in its plate holes.
- **Finding its place.** A guide that can slide on the jaw before its screws are in carries
  its cuts with it. The check presses each kept end's seat on at its middle, along the bone's
  mean normal there, and tries every rigid motion that lifts neither off; a motion that would
  press one end and lift the other is turned until it does neither. It reports how far the
  loosest motion carries any point of a cut's face along the arch before the seat meets bone.
  The candidate motions include the contact's softest directions, the smallest singular
  vectors of the seat's normals, because random motions missed a free slide. The loosest are
  then moved for real, step by step. The bone is smoothed 0.6 mm for this: the guide copies
  the scan's voxel steps, and on the phantom those alone held it to 1.2 mm, a place it cannot
  really find. Five things were found by testing:
  - The first measure counted rocking about an axis along the arch, which hardly moves the
    cuts. It now measures the cuts' faces.
  - On the phantom, a bar the same all along its arch, the guide slides freely, joined or
    not, and the check says so.
  - A guide on a flat block slides freely. The same guide over a 2 mm ridge is held to
    0.56 mm: its 0.3 mm gaps, plus the turn they allow, carried to the far corner of a cut
    face 5 mm inside the bone.
  - Pressing a joined guide at its seat's middle pressed nothing: on a real jaw that middle
    lies over the bone taken out, or in the air inside the arch. Each kept end is now pressed
    on its own.
  - Joined, both cuts move together, so the gap between them keeps its length and its angles:
    the fibula's pieces still fill it, only placed off the plan. Apart, each piece lands off
    the plan on its own, and the gap can come out longer or shorter by the sum of the two,
    which the report gives.
- **On a real jaw.** The guide was made through the app's own session, at printing
  resolution, on BoneReconstructionPlanner's public head CT (512 × 512 × 207 voxels of
  0.34 × 0.34 × 0.63 mm), for a resection of 62.2 mm of the front of the jaw whose lesion has
  left only a thin strip of the lower border. That jaw found five faults the phantom had not,
  all now fixed:
  - The planning box was drawn round the arch curve, which in this scan runs through the
    teeth, so it cut off the lower border 35 mm and more under it. The box is now drawn from
    each station's own frame, 55 mm down, 22 up and 38 out either way.
  - A grid keeps the largest bone in its box. In a piece's box that was not always the jaw it
    sits on, since where the lesion has thinned the cortex below the threshold the jaw falls
    into pieces. A piece's grid now keeps every bone that holds the guide's anchors, points
    deep in the bone it sits on.
  - A section through the front of the jaw holds the teeth and the jaw's body apart, and the
    profile jumped between them. The body is now the section's lowest piece of any size, and
    a station whose lower border lies more than 6 mm from its neighbours' is measured again
    near theirs.
  - The bar followed the bone, so it broke where the lesion had eaten the bone. It now runs
    on a line drawn from the two cuts' lower borders and outer faces, and is made even where
    no bone is near.
  - The lift-off map, built from the grid's points, fell short of the bone's surface by up to
    a step, and the guide caught 0.12 mm as it came off. Built from the surface itself and
    rounded up two cells, it cut a tenth of every sleeve on the phantom. Built finely, its
    empty cells filled but none raised, it let a cell keep the height of lower bone beside
    higher bone. It also missed thin bone that the guide's own grid holds and the planning
    grid does not. The guide caught again, by up to 0.57 mm. The map is now made from the grid
    each piece is made on, in 0.25 mm cells raised once, with the planning grid's bone beyond
    that grid's box. A sleeve that grid would not keep whole is not drilled.

  Now every way of joining it passes. Each piece stands 0.31 to 0.38 mm off the bone at its
  closest and lifts straight off. A 0.40 mm blade runs down its 1.00 mm slots with 0.60 mm of
  play and can lean 1.3 to 1.8°. Every slot spans the jaw's whole height, and none lets the
  saw into the jaw that stays. Its screws stand 7 to 16 mm over the lower border and 8.9 mm or
  more from their cuts. Of the five plate holes it is to drill, four are drilled, 7.3 mm or
  more from their cuts. The fifth would catch its sleeve on the bone as the guide comes off,
  whichever way the guide is joined. The fibula's three pieces lie end to end from cut to
  cut. The seats are 21 cm² joined by the bar, 37 cm² seated, and 15 cm² for each separate
  piece. Pressed on, the guide could still slide before its screws are in: 3.1 mm joined by
  the bar, 2.0 mm seated, and 1.6 mm for each separate piece, so the gap between the cuts
  can come out 3.2 mm off. In patients, placed templates have been found 3.1 and 3.8 mm off
  the plan at their two ends, on average (Weijs 2016): the same order as the slide found
  here. In a trial, the gap slot guides left came within 0.37 mm (one SD) of the plan's
  (El-Mahallawy 2024), and a joined guide keeps its gap wherever it lands. This jaw's body is
  too even to hold a guide by shape alone to the 0.5 mm the check asks. Its screws, put in
  where it sits, hold the cuts.
- **What it does not see.** The mandibular canal, the mental foramen and the roots are not
  traced. Every screw and drill is to be checked on the scan; the AO puts screws 5 to 6 mm
  below the mental foramen.
