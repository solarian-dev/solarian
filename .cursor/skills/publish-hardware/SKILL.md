---
name: publish-hardware
description: Add a robot arm, gripper, mobile base, collector, or sensor to the Solarian hardware directory (solarian-docs public/hardware, shown at /hardware/<slug>). Use when publishing hardware, adding a hardware page, or listing a new device next to arm-1 or gripper-1.
---

# Publish hardware

The directory lives in the **solarian-docs** repo, not in the solarian package.
Each device is `public/hardware/<slug>/`. The index and detail pages read every
folder that contains `hardware.json`; there is no navigation list to edit.
`src/lib/hardware-types.ts` is the schema.

Copy an existing entry before inventing structure. `public/hardware/arm-1/`
is the reference for an arm with a MuJoCo viewer; `gripper-1` for a tool that
mates to one; `lumi-collector` for a device with no model.

## 1. Write `hardware.json`

Slug is kebab-case and must equal the folder name.

Take every fact from the plugin, not from memory:

- README and the module class: degrees of freedom, joint names, motors, bus, rate, control modes.
- The MJCF the module loads: joint names for `model.poses`, the flange (or other) site for `pairsWith`.
- `assets/<name>_description/config.json`: the Onshape URL, when the model was exported from one.
- `pyproject.toml`: the PyPI name for `plugins` (the install name, e.g. `solarian-edulite-a3`).

`description` is plain text plus `[label](https://...)` links. `plugins` are
Plugin Directory slugs, the packages that drive the device. `usage` is one
Python snippet of a `Robot` attaching the module by name. `pairsWith` lists
hardware that bolts on, with the parent and child site names from the two MJCFs.
`model.poses` are joint positions in MJCF units (radians, metres), inside the
joint ranges. A missing or wrong number is worse than a short spec list.

`media` can start as `[]`. The viewer fills it in step 3.

## 2. Sync the model

Add the slug to `SOURCES` in `solarian-docs/scripts/sync-hardware-models.mts`.
The path is the MJCF inside the solarian monorepo
(`plugins/solarian-<name>/...`). `SOLARIAN_PATH` overrides the default
`../solarian`.

```bash
cd solarian-docs
npm run hardware:sync -- <slug>
```

That copies the MJCF and only the meshes it references into
`public/hardware/<slug>/model/`, compiles it, and writes `model/manifest.json`.
The page throws if `model` is set and the manifest is missing. Commit the
copied model with the entry; do not copy meshes by hand.

## 3. Capture cover and sketch

`npm run dev` in solarian-docs, then open `/hardware/<slug>`. In development
the viewer shows **Save cover (dev)** and **Save sketch (dev)**. They POST to
`/api/hardware/media`, which writes `media/cover.png` or the next
`media/sketch-N.png` and appends the item to `hardware.json`. The page starts
in a cycling demo: switch to Shaded, stop the demo, apply the pose the cover
should show, turn Turntable off, and Reset view. Save cover crops to the model
on black and leaves out the floor. Save sketch draws the exploded line view
from the current camera. Do not draw or download stand-in images.

A YouTube assembly video is a `media` item with `kind: "video"` and the watch
URL. Add one only when the repo or the user points at a real video.

## 4. Check

Reload `/hardware/<slug>` and `/hardware`. The viewer loads, the joint table
matches the MJCF, pose buttons stay inside the ranges, and a paired device
mounts on the named site. `getAllHardware()` validates the entry at request
time: a missing field or media file fails the page.
