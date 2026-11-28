# Omafaze

Face unlock for [Omarchy](https://omarchy.org/) 4, based on
[omaFace](https://github.com/L0adn9/omaface). Look at the screen to unlock,
sign in through SDDM, answer `sudo`, or approve a system prompt. Your password
remains available in each place.

It looks and moves like the rest of Omarchy: the lock screen and system prompt
are built from Omarchy's own interface. The little pixel mark scans, turns into
a check when it knows you, and shakes when it does not. The CLI and scanner are
written in Rust, with CPU inference through ONNX Runtime.

<p align="center">
  <img src="docs/images/omafaze-mark.gif" alt="The Omafaze mark: idle, scanning, a pixel check mark on success, and a shake on failure" width="200">
</p>

[Install](#install) · [How it looks](#how-it-looks) · [How it works](#how-it-works) ·
[Performance](#performance) · [Source layout](#source-layout)

## What you need

- **Omarchy 4 on x86_64 Arch Linux.** The package includes patch profiles for
  the Omarchy 4.0 and 4.5 Quickshell layouts. Login-screen integration requires
  SDDM; you can use the other features without it.
- **A camera.** Omafaze prefers a supported infrared (Windows Hello) camera
  and falls back to a regular webcam. Some IR cameras need a separate emitter
  driver.
- **ONNX Runtime.** The Arch package declares `onnxruntime-cpu` and uses seven
  checksummed model files. OpenCV and Python are not runtime dependencies.
  A supported TPM 2.0 is optional for sealing the enrollment key.

## Install

This repository provides source for building an Arch package. Clone it, then follow the
[package build guide](packaging/README.md) to install the build dependencies,
fetch the pinned models, and build the archive:

```sh
git clone https://github.com/palprateek/omafaze.git
cd omafaze
```

From the same shell where you built the package, install the archive and run
the setup preview **as your desktop user**:

```sh
sudo pacman -U "$package"
omafaze setup --dry-run
omafaze setup
omafaze enroll
omafaze test
```

The package only puts files on disk. `omafaze setup` configures PAM, systemd
sockets, and the desktop integration. Open **Omafaze** from the app launcher
or run `omafaze settings` to manage places, appearances, and preferences.

**Switching from omaFace (original or Rust)?** Before installing Omafaze, run
`omaface uninstall --keep-data` using the old CLI and remove the old package,
if installed. Both products manage the same PAM and Omarchy integrations.
Omafaze has its own gallery: run `omafaze enroll` after setup. The previous
gallery stays available to the old installation if you switch back.

Terminal enrollment shows the percentage of captured head-turn segments and
the current instruction, for example `54%  Keep going`.

## How it looks

`omafaze settings` shows where face authentication is enabled and lets you
manage attention checks and enrolled appearances. During enrollment, a ring
fills as you move your head. The lock screen keeps the password field available
while scanning.

## Where it is used

| Place | When it scans |
| --- | --- |
| Lock screen | On activity after locking or waking, or when you choose the face prompt. |
| Login (SDDM) | When the greeter appears; press Enter in the empty password field to retry. |
| `sudo` | Press Enter at the Omafaze prompt. Other keys let you use your password. |
| System prompts (polkit) | Choose face unlock by clicking the mark or pressing Enter, or type your password. |

Switch any of these off in Settings or with `omafaze disable <place>`.

### Ask first

By default, `sudo` and system prompts wait for you to choose Omafaze before
opening the camera. `omafaze set confirm off` can skip the prompt on supported
IR setups. For regular webcams, `sudo` and system prompts still ask first.

### Require attention

Attention checking is on by default. The candidate scanner uses Iris and
gaze models to check eye openness and gaze, along with head pose. If face
authentication is inconsistent, use
`omafaze test` to diagnose it and try enrolling again in your usual position.

## Laptops without an IR camera

A regular webcam can be used for the same four places. In addition to matching
your face, the RGB path uses two Silent-Face presentation-attack detection
models and looks for multiple qualifying frames. A passive webcam check is
not a guarantee against photos, recordings, or masks. **Head turns** adds an
optional challenge, and `omafaze set rgb_fallback off` restricts face
authentication to IR. Webcam and IR enrollments are kept apart.

## How it works

```mermaid
flowchart LR
    A["Lock · SDDM · sudo · polkit"] --> B["PAM helper"]
    B --> C["Socket-activated broker"]
    C --> D["Unprivileged camera scanner"]
    D -->|Scan result| C
    C -->|Authorization result| B
```

- **Password fallback.** When face authentication is unavailable, declined, or
  unsuccessful, the PAM conversation can continue with the password.
- **Process isolation.** The broker owns authorization, lockout, and template
  writes and does not open the camera. The scanner receives a template
  snapshot and can use V4L2 devices without direct access to the gallery.
  Neither process needs network access.
- **Local enrollment.** YuNet finds faces and SFace produces the templates.
  The package saves templates rather than camera images. The broker can use
  TPM-backed sealing when configured and supported.
- **Native desktop integration.** Setup builds the `io.github.palprateek.omafaze`
  plugin from the installed Omarchy lock and polkit sources. If the patches
  don't match, the builder refuses to write a partial plugin.

## Security, honestly

- **Face authentication is local.** `sudo` and polkit require an active
  local session for face authentication. Remote `sudo` uses the password.
- **Repeated failed matches pause face authentication.** Lockout applies
  to the face path; using a password remains possible.
- **Recognition depends on the camera and conditions.** The scanner
  checks identity, attention, and—in RGB mode—presentation attacks.
  These checks are not proof of resistance to every presentation attack.

## Performance

The experimental Rust scanner's reported `candidate_scanner::verify`
benchmark was **1.68–1.82× faster on RGB** and **1.56–1.62× faster on IR**
than original omaFace's C++ scanner. The Arch package uses the candidate
scanner; these historical measurements cover its verification path.

In a separate single-host benchmark, median `omafaze --help` startup was
**0.322 ms for Rust** vs. **1.852 ms for original omaFace** over 300 runs
per version. This measures CLI startup only. See the
[complete tables and benchmark method](docs/performance.md).

## Commands

| Command | What it does |
| --- | --- |
| `omafaze status` | Show setup, enabled places, and appearances; add `--json` for structured output. |
| `omafaze setup --dry-run` | Preview the PAM, systemd, and desktop changes. |
| `omafaze settings` | Open the settings window. |
| `omafaze enroll [--name NAME]` | Enroll a new face or appearance. |
| `omafaze test` | Run a recognition check. |
| `omafaze rename <N> <name>` / `omafaze remove <N\|all>` | Manage enrollments. |
| `omafaze enable <place>` / `omafaze disable <place>` | Control `lock`, `login`, `sudo`, or `polkit`. |
| `omafaze set <key> <value>` | Change settings such as `attention`, `confirm`, `rgb_fallback`, or `head_turns`. |
| `omafaze cameras` / `omafaze emitter` | List cameras or check the IR emitter. |
| `omafaze doctor` / `omafaze sync` | Diagnose the installation or rebuild the shell plugin. |
| `omafaze uninstall [--keep-data]` | Restore the stock integrations and optionally keep Rust enrollment and settings. |

## Troubleshooting, updates, and removal

- **Camera missing or wrong camera:** run `omafaze cameras` and
  `omafaze doctor`. To select a device explicitly, use
  `omafaze set device /dev/videoN`.
- **IR camera sees no face:** use `omafaze emitter` to check whether the
  illuminator is working. Some devices require `linux-enable-ir-emitter`.
- **Shell integration stops working after an update:** run `omafaze doctor`
  and `omafaze sync`. The installed post-update hook runs
  `omafaze doctor --after-update` when Omarchy updates.
- **Remove or roll back:** run `omafaze uninstall --keep-data` to restore
  the stock PAM and desktop integrations while retaining your Rust gallery.
  Then remove the package with `sudo pacman -R omafaze`. Omit
  `--keep-data` to remove Rust enrollment and managed settings too.

## Files

| Path | Contents |
| --- | --- |
| `/usr/bin/omafaze` | CLI and setup entry point |
| `/usr/lib/omafaze/` | Broker/scanner executable and PAM components |
| `/usr/share/omafaze/` | Model files, plugin assets, and default configuration |
| `/etc/omafaze/config` | Active settings after setup |
| `/var/lib/omafaze/rust/` | Rust enrollment data |
| `/var/lib/omafaze/rust-install/` | Managed setup state and PAM backups |
| `~/.config/omarchy/plugins/io.github.palprateek.omafaze/` | Generated per-user desktop plugin |

## Source layout

| Directory | Contents |
| --- | --- |
| [`crates/omafaze/`](crates/omafaze/) | CLI, setup and rollback, plugin builder, and CLI tests |
| [`crates/omafaze-pam/`](crates/omafaze-pam/) | PAM conversation and terminal helper |
| [`crates/runtime/`](crates/runtime/) | Cargo workspace for the [scanner and broker](crates/runtime/crates/faceid-engine/), [camera and inference core](crates/runtime/crates/faceid-core/), and [PAM module](crates/runtime/crates/faceid-pam-module/) |
| [`crates/candidate-scanner/`](crates/candidate-scanner/) | Candidate camera integration and separate, broker-owned gallery, using the `crates/original-*` ports |
| [`integration/`](integration/) | systemd services, PAM templates, polkit policy, and Quickshell/SDDM assets |
| [`packaging/`](packaging/) | Arch `PKGBUILD`, model checksums, build and verification scripts |
| [`docs/`](docs/) | Performance results, source provenance, and UI illustrations |

## Credits

The original [omaFace](https://github.com/L0adn9/omaface) project by L0adn9
provided the user experience, command contract, and desktop integration.
The packaged models come from OpenCV Zoo (YuNet and SFace), Minivision
(Silent-Face), and MediaPipe (face landmarks). See [LICENSE](LICENSE),
[NOTICE](NOTICE), [source provenance](docs/provenance.md), and the
[model attributions](packaging/models/SOURCES).

Omarchy is a registered trademark of 37signals LLC. Omafaze is an
independent community project.
