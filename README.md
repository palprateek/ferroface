# omaFace Rust

Face unlock for [Omarchy](https://omarchy.org/) 4, based on
[omaFace](https://github.com/L0adn9/omaface). Look at the screen to unlock,
sign in through SDDM, answer `sudo`, or approve a system prompt. Your password
remains available in each place.

It looks and moves like the rest of Omarchy: the lock screen and system prompt
are built from Omarchy's own interface. The little pixel mark scans, turns into
a check when it knows you, and shakes when it does not. The CLI and scanner are
written in Rust, with CPU inference through ONNX Runtime.

<p align="center">
  <img src="docs/images/omaface-mark.gif" alt="The omaFace mark: idle, scanning, a pixel check mark on success, and a shake on failure" width="200">
</p>

[Install](#install) · [How it looks](#how-it-looks) · [How it works](#how-it-works) ·
[Performance](#performance) · [Source layout](#source-layout)

## What you need

- **Omarchy 4 on x86_64 Arch Linux.** The package includes patch profiles for
  the Omarchy 4.0 and 4.5 Quickshell layouts. Login-screen integration requires
  SDDM; you can use the other features without it.
- **A camera.** omaFace prefers a supported infrared (Windows Hello) camera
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
git clone https://github.com/palprateek/omaface-rust-public.git
cd omaface-rust-public
```

From the same shell where you built the package, install the archive and run
the setup preview **as your desktop user**:

```sh
sudo pacman -U "$package"
omaface setup --dry-run
omaface setup
omaface enroll
omaface test
```

The package only puts files on disk. `omaface setup` configures PAM, systemd
sockets, and the desktop integration. Open **omaFace** from the app launcher
or run `omaface settings` to manage places, appearances, and preferences.

**Switching from original omaFace?** First run the original installation's
`omaface uninstall --keep-data`, then remove its package if installed. The two
packages use the same system paths and cannot be installed side by side. Rust
keeps a separate gallery, so enroll again after setup.

**Upgrading from Rust `0.1.0-6`?** The candidate scanner uses a new gallery.
Enroll afresh with `omaface enroll`. The old gallery stays available to the
older package if you roll back without uninstalling.

Terminal enrollment shows the percentage of captured head-turn segments and
the current instruction, for example `54%  Keep going`.

## How it looks

The screenshots below are from the [original omaFace project](https://github.com/L0adn9/omaface)
and show the interface the Rust port inherits.

<table>
  <tr>
    <td width="50%"><img src="docs/images/system-prompt.png" alt="A system prompt with face and password options"></td>
    <td width="50%"><img src="docs/images/sudo.png" alt="A sudo prompt offering face authentication or password"></td>
  </tr>
  <tr>
    <td><sub>System prompts wait for you: click or press Enter for omaFace, or type your password.</sub></td>
    <td><sub><code>sudo</code> asks the same way in the terminal.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/settings.png" alt="The omaFace settings window: places, attention, ask first, and appearances"></td>
    <td><img src="docs/images/enroll.png" alt="Enrollment progress and camera preview"><br><br><img src="docs/images/lock-screen-scan.png" alt="The lock screen scanning above the password field"></td>
  </tr>
  <tr>
    <td><sub>Manage where omaFace is used, attention, and appearances in Settings.</sub></td>
    <td><sub>Enrollment guides you through a capture. The lock screen keeps the password field available.</sub></td>
  </tr>
</table>

## Where it is used

| Place | When it scans |
| --- | --- |
| Lock screen | On activity after locking or waking, or when you choose the face prompt. |
| Login (SDDM) | When the greeter appears; press Enter in the empty password field to retry. |
| `sudo` | Press Enter at the omaFace prompt. Other keys let you use your password. |
| System prompts (polkit) | Choose face unlock by clicking the mark or pressing Enter, or type your password. |

Switch any of these off in Settings or with `omaface disable <place>`.

### Ask first

By default, `sudo` and system prompts wait for you to choose omaFace before
opening the camera. `omaface set confirm off` can skip the prompt on supported
IR setups. For regular webcams, `sudo` and system prompts still ask first.

### Require attention

Attention checking is on by default. The candidate scanner uses Iris and
gaze models to check eye openness and gaze, along with head pose. If face
authentication is inconsistent, use
`omaface test` to diagnose it and try enrolling again in your usual position.

## Laptops without an IR camera

A regular webcam can be used for the same four places. In addition to matching
your face, the RGB path uses two Silent-Face presentation-attack detection
models and looks for multiple qualifying frames. A passive webcam check is
not a guarantee against photos, recordings, or masks. **Head turns** adds an
optional challenge, and `omaface set rgb_fallback off` restricts face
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
- **Native desktop integration.** Setup builds the `io.github.l0adn9.omaface`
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

In a separate single-host benchmark, median `omaface --help` startup was
**0.322 ms for Rust** vs. **1.852 ms for original omaFace** over 300 runs
per version. This measures CLI startup only. See the
[complete tables and benchmark method](docs/performance.md).

## Commands

| Command | What it does |
| --- | --- |
| `omaface status` | Show setup, enabled places, and appearances; add `--json` for structured output. |
| `omaface setup --dry-run` | Preview the PAM, systemd, and desktop changes. |
| `omaface settings` | Open the settings window. |
| `omaface enroll [--name NAME]` | Enroll a new face or appearance. |
| `omaface test` | Run a recognition check. |
| `omaface rename <N> <name>` / `omaface remove <N\|all>` | Manage enrollments. |
| `omaface enable <place>` / `omaface disable <place>` | Control `lock`, `login`, `sudo`, or `polkit`. |
| `omaface set <key> <value>` | Change settings such as `attention`, `confirm`, `rgb_fallback`, or `head_turns`. |
| `omaface cameras` / `omaface emitter` | List cameras or check the IR emitter. |
| `omaface doctor` / `omaface sync` | Diagnose the installation or rebuild the shell plugin. |
| `omaface uninstall [--keep-data]` | Restore the stock integrations and optionally keep Rust enrollment and settings. |

## Troubleshooting, updates, and removal

- **Camera missing or wrong camera:** run `omaface cameras` and
  `omaface doctor`. To select a device explicitly, use
  `omaface set device /dev/videoN`.
- **IR camera sees no face:** use `omaface emitter` to check whether the
  illuminator is working. Some devices require `linux-enable-ir-emitter`.
- **Shell integration stops working after an update:** run `omaface doctor`
  and `omaface sync`. The installed post-update hook runs
  `omaface doctor --after-update` when Omarchy updates.
- **Remove or roll back:** run `omaface uninstall --keep-data` to restore
  the stock PAM and desktop integrations while retaining your Rust gallery.
  Then remove the package with `sudo pacman -R omaface-rust`. Omit
  `--keep-data` to remove Rust enrollment and managed settings too.

## Files

| Path | Contents |
| --- | --- |
| `/usr/bin/omaface` | CLI and setup entry point |
| `/usr/lib/omaface/` | Broker/scanner executable and PAM components |
| `/usr/share/omaface/` | Model files, plugin assets, and default configuration |
| `/etc/omaface/config` | Active settings after setup |
| `/var/lib/omaface/rust/` | Rust enrollment data |
| `/var/lib/omaface/rust-install/` | Managed setup state and PAM backups |
| `~/.config/omarchy/plugins/io.github.l0adn9.omaface/` | Generated per-user desktop plugin |

## Source layout

| Directory | Contents |
| --- | --- |
| [`crates/omaface/`](crates/omaface/) | CLI, setup and rollback, plugin builder, and CLI tests |
| [`crates/omaface-pam/`](crates/omaface-pam/) | PAM conversation and terminal helper |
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

Omarchy is a registered trademark of 37signals LLC. omaFace Rust is an
independent community project.
