<div align="center">

<img src="docs/images/omafaze-mark.gif" alt="The Omafaze mark: idle, scanning, a pixel check mark on success, and a shake on failure" width="160">

# Omafaze

**Rust-native face unlock for [Omarchy](https://omarchy.org/) 4 — IR & webcam support, isolated scanner, always-on password fallback.**

[![Latest Release](https://img.shields.io/github/v/release/palprateek/omafaze?label=release&style=flat-square)](https://github.com/palprateek/omafaze/releases/latest)
[![Arch x86_64](https://img.shields.io/badge/Arch_Linux-x86__64-1793d1?style=flat-square&logo=archlinux&logoColor=white)](#install)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

Look at the screen to unlock, sign in at SDDM, answer `sudo`, or approve a system prompt.
No Python or OpenCV runtime required — your password keeps working everywhere, always.

[Install](#install) · [How it looks](#how-it-looks) · [Where it is used](#where-it-is-used) · [Performance](#performance) · [How it works](#how-it-works) · [Security](#security-honestly) · [Commands](#commands) · [Troubleshooting](#troubleshooting)

</div>

---

It looks and moves like the rest of Omarchy: the lock screen and polkit dialog are built from Omarchy's own Quickshell interface, with a crisp pixel mark that scans, turns into a check when it knows you, and shakes when it does not. Under the hood, the CLI, broker, PAM helper, and camera scanner are written in native Rust using CPU inference via ONNX Runtime.

## What you need

- **Omarchy 4 on x86_64 Arch Linux.** Includes verified patch profiles for both **Omarchy 4.0 and 4.5** Quickshell layouts. SDDM integration adds login-screen unlock (optional if you use another greeter).
- **A camera.** Omafaze automatically prefers a supported infrared (Windows Hello) camera and falls back to a regular RGB webcam with liveness checks (see [Laptops without an IR camera](#laptops-without-an-ir-camera)).
- **`onnxruntime-cpu` (ONNX Runtime shared library) and 7 pinned models.** OpenCV and Python are **not** runtime dependencies. A TPM 2.0 device is optional for sealing enrolled template keys via `systemd-creds`.

---

## Install

**Omarchy Plugin Marketplace:** Omafaze requires manual setup. Start with the signed Arch package below. The repository's marketplace service is inert; enabling it does not activate face unlock or replace Omarchy's lock screen or polkit agent. `omafaze setup` builds the active service from the Omarchy files installed on your machine and requests authorization for system changes.

If you already added the repository with `omarchy plugin add` and have not run Omafaze setup, remove that checkout before following the package instructions. Both use the same plugin ID:

```sh
omarchy plugin remove io.github.palprateek.omafaze
```

### Download the signed Arch package (recommended)

Download `v0.1.0-11` from [GitHub Releases](https://github.com/palprateek/omafaze/releases/latest), then verify its SHA-256 digest and detached PGP signature before installing:

```sh
pkg_dir=$(mktemp -d)
gpg_dir="$pkg_dir/gnupg"
mkdir -m 700 "$gpg_dir"
base=https://github.com/palprateek/omafaze/releases/download/v0.1.0-11

curl -fsSL -o "$pkg_dir/omafaze-0.1.0-11-x86_64.pkg.tar.zst" \
  "$base/omafaze-0.1.0-11-x86_64.pkg.tar.zst"
curl -fsSL -o "$pkg_dir/omafaze-0.1.0-11-x86_64.pkg.tar.zst.sig" \
  "$base/omafaze-0.1.0-11-x86_64.pkg.tar.zst.sig"
curl -fsSL -o "$pkg_dir/SHA256SUMS" "$base/SHA256SUMS"
curl -fsSL -o "$pkg_dir/SIGNING-PUBLIC-KEY.asc" "$base/SIGNING-PUBLIC-KEY.asc"

(cd "$pkg_dir" && sha256sum -c SHA256SUMS)
gpg --homedir "$gpg_dir" --import "$pkg_dir/SIGNING-PUBLIC-KEY.asc"
gpg --homedir "$gpg_dir" --verify \
  "$pkg_dir/omafaze-0.1.0-11-x86_64.pkg.tar.zst.sig" \
  "$pkg_dir/omafaze-0.1.0-11-x86_64.pkg.tar.zst"
```

Confirm that `gpg --verify` prints a good signature from primary key fingerprint
`DDB7 F5DF DB28 7370 0EF8  2E5B 7281 836A 74C6 477E` before installing.

> [!NOTE]
> **Switching from omaFace (original or legacy Rust)?** Before installing Omafaze, restore your stock PAM and shell configuration with the old CLI and remove the old conflicting package:
> ```sh
> omaface uninstall --keep-data
> sudo pacman -R omaface   # or: sudo pacman -R omaface-rust
> ```
> Omafaze keeps its own isolated gallery so your previous gallery stays untouched if you ever switch back.

Install the verified archive, then preview and activate setup **as your desktop user**:

```sh
sudo pacman -U "$pkg_dir/omafaze-0.1.0-11-x86_64.pkg.tar.zst"
rm -rf "$pkg_dir"

omafaze setup --dry-run
omafaze setup
omafaze enroll
omafaze test
```

The Arch package only places files on disk — `omafaze setup` wires up PAM, systemd sockets, and the Omarchy shell plugin. During `omafaze enroll`, follow the capture bar (`[███████████░░░░░░░░░]  55%  Slowly turn your head in a circle`) and run `omafaze list` to view stored appearances. Afterward, open **Omafaze** from your app launcher or run `omafaze settings` to configure places, preferences, and appearances.

### Build from source (optional)

Prefer building locally? Clone the repository and follow the [package build guide](packaging/README.md) to install build dependencies, fetch the seven pinned models, verify the staged root, and produce the `.pkg.tar.zst` archive cleanly offline:

```sh
git clone https://github.com/palprateek/omafaze.git
cd omafaze
```

Install the generated `"$package"` archive with `sudo pacman -U "$package"` and run `omafaze setup --dry-run`, `omafaze setup`, `omafaze enroll`, and `omafaze test` as shown above.

---

## How it looks

<table>
  <tr>
    <td width="50%"><img src="docs/images/system-prompt.png" alt="Omarchy polkit prompt offering Omafaze face unlock or password"></td>
    <td width="50%"><img src="docs/images/sudo.png" alt="sudo prompt in terminal: Enter for Omafaze, any other key for password"></td>
  </tr>
  <tr>
    <td><sub><strong>Polkit prompts:</strong> click the Omafaze mark or press Enter, or start typing your password right away.</sub></td>
    <td><sub><strong>Terminal <code>sudo</code>:</strong> asks before turning on the camera — Enter scans, any other key goes straight to your password.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/settings.png" alt="Omafaze settings window showing places, attention checks, and appearances"></td>
    <td><img src="docs/images/enroll.png" alt="Enrollment ring filling as head-turn poses are captured"><br><br><img src="docs/images/lock-screen-scan.png" alt="Lock screen scanning above the active password field"></td>
  </tr>
  <tr>
    <td><sub><strong>Native Settings:</strong> toggle places, attention checks, webcam fallback, and up to 3 appearances.</sub></td>
    <td><sub><strong>Guided enrollment & lock screen:</strong> live head-turn capture ring and unobtrusive lock scan above the password field.</sub></td>
  </tr>
</table>

---

## Where it is used

| Place | When it scans | Password & notes |
| --- | --- | --- |
| **Lock screen** | On activity after locking or waking, or by clicking the mark | Password field stays ready while scanning; recent self-locks wait briefly |
| **Login (SDDM)** | Automatically when the greeter appears | Press `Enter` in the empty password box to rescan, or type your password |
| **`sudo`** | After pressing `Enter` at the Omafaze prompt | Any other key immediately routes to your password without echoing |
| **System prompts (polkit)** | After clicking the mark or pressing `Enter` | Typing captures directly into the password field, nothing lost |

Disable any surface anytime in Settings or via `omafaze disable <place>`.

### Ask first

Unlocking a locked screen or SDDM session scans right away. By contrast, `sudo` and system prompts approve privileged changes, so **Omafaze waits up to 30 seconds** (`timeout_choose`) for you to confirm (`Enter` or click) before opening the camera — or switches straight to your password the moment you type anything else.

`omafaze set confirm off` skips the wait on supported IR setups. On regular webcams, `sudo` and system prompts always ask first.

### Require attention

Enabled by default. Omafaze only unlocks when **both eyes are open and looking at the screen**, preventing unlocks if you are asleep, glancing at your phone, or turned away:

- Every matching frame passes through MediaPipe **Iris** (eyelid openness), **MobileOne-S0 gaze** (looking at the display vs. enrollment baseline), and **head-pose** checks.
- Looking anywhere on the display counts — you don't need to stare directly into the camera lens.
- Failed attention checks never count against lockout. If heavy glasses glare interferes even though `omafaze test` recognizes your face, try re-enrolling in your normal posture or toggle `omafaze set attention off`.

---

## Laptops without an IR camera

No Windows Hello IR sensor? Omafaze uses your regular webcam across all four surfaces automatically, running three checks in parallel on every attempt:

1. **Passive anti-spoofing:** Dual Minivision **Silent-Face** models (`MiniFASNetV2` + `MiniFASNetV1SE`) verify live skin/depth cues across `8` consecutive qualifying frames (`match_frames_rgb=8`).
2. **Attention gate:** Open eyes, gaze on screen, and frontal pose.
3. **Stricter identity threshold:** Default cosine similarity floor `0.60` on RGB (vs. `0.55` on IR; privileged `sudo`/`polkit` enforce stricter gates).

For maximum security on a webcam, enable randomized active **Head turns** (`omafaze set head_turns on`) so prerecorded video cannot anticipate the prompt, or restrict face unlock strictly to IR hardware with `omafaze set rgb_fallback off`. Webcam and IR galleries are stored separately.

---

## Performance

Replacing Python/OpenCV with native Rust + CPU ONNX Runtime eliminates OpenCV's runtime overhead and cold-start latency:

### Candidate scanner verification (`candidate_scanner::verify`)

| Camera | CPU clock | Original C++ | Omafaze Rust | Speedup (`C++ / Rust`) |
| --- | --- | ---: | ---: | ---: |
| RGB | Low clock | 66.95 ms | 36.79 ms | **1.82×** |
| RGB | 4.5 GHz | 31.65 ms | 18.83 ms | **1.68×** |
| IR | Low clock | 49.17 ms | 31.52 ms | **1.56×** |
| IR | 4.5 GHz | 25.86 ms | 16.00 ms | **1.62×** |

### CLI cold-start (`omafaze --help`, 300 measured runs)

| Version | Median | 95th percentile | Speedup |
| --- | ---: | ---: | ---: |
| Original omaFace (Bash) | 1.852 ms | 2.100 ms | — |
| **Omafaze (Rust)** | **0.322 ms** | **0.406 ms** | **5.75× faster** |

See [docs/performance.md](docs/performance.md) for benchmark scope, CPU pinning details, and reproduction scripts.

---

## How it works

```mermaid
flowchart LR
    A["Lock · SDDM · sudo · polkit"] --> B["PAM helper"]
    B --> C["Socket-activated broker (root)"]
    C -->|Template snapshot| D["Unprivileged scanner (omafaze-scan)"]
    D -->|Match & attention result| C
    C -->|Allow / Fallback to password| B
```

- **Zero idle daemon:** Both `omafaze@.service` and `omafaze-scan@.service` are socket-activated on demand, open the camera only for the prompt duration, and exit as soon as verification finishes or is cancelled. No GPU/OpenCL context is woken.
- **Process & privilege isolation:** The broker owns gallery storage, TPM sealing, and lockout enforcement without ever opening `/dev/video*`. The unprivileged `omafaze-scan` worker receives only a template snapshot over a private root-only socket (`0600`), runs with no network access and read-only filesystem protections, and proposes observations that the broker independently validates.
- **Offline local biometrics:** YuNet detects faces and SFace extracts embeddings — no raw images are ever saved, and everything stays offline. Enrolled keys seal via TPM 2.0 (`systemd-creds`) automatically when available.
- **Verified desktop handover:** `omafaze setup` builds the `io.github.palprateek.omafaze` plugin directly from Omarchy's installed lock and polkit files (`profiles.json`). If upstream Omarchy QML diverges and patches don't match cleanly, the builder refuses to write a partial lock screen.

---

## Security, honestly

- **Convenience layer, not a password replacement:** Every Omafaze PAM entry is `sufficient` above your existing password line. Failures, timeouts, closed lids, or hardware issues cleanly fall through to password entry.
- **Local seat only:** `sudo` and polkit face scans require an active local `logind` session on a real seat — remote `ssh` sessions always use password authentication.
- **Privilege thresholds & lockouts:** IR verification pauses for `5` minutes after `5` consecutive non-matching scans (`max_failures=5`, `lockout_s=300`); RGB webcam authentication pauses after `3` failed scans until you unlock with your password. You can tune thresholds with `omafaze set threshold 0.60`.
- **Single-face enforcement:** Unlocks only when the enrolled face is in view without an unrecognized face in the scene.

---

## Commands

| Command | Purpose |
| --- | --- |
| `omafaze status [--json]` | Show camera status, service readiness, enabled places, and appearances |
| `omafaze list [--json]` | List stored face appearances, camera lane (`IR`/`RGB`), sample counts, and timestamps |
| `omafaze setup [--dry-run]` | Preview or apply PAM, systemd, SDDM, and Quickshell integration |
| `omafaze settings` | Open the graphical Omafaze settings window |
| `omafaze enroll [--name NAME]` | Capture up to 3 appearances (e.g., with/without glasses) |
| `omafaze test` | Live camera test with similarity scores, eye/gaze state, and liveness diagnostics |
| `omafaze rename <N> <name>` / `remove <N\|all>` | Manage enrolled appearances |
| `omafaze enable\|disable <place\|all>` | Toggle `lock`, `login`, `sudo`, or `polkit` |
| `omafaze set <key> <value>` | Configure `attention`, `confirm`, `head_turns`, `rgb_fallback`, `threshold`, `threshold_rgb`, `match_frames`, `device`, and timeouts |
| `omafaze cameras` / `emitter` | List V4L2 cameras or verify whether the IR illuminator pulses |
| `omafaze doctor` / `sync` | Run diagnostics or rebuild the shell plugin after Omarchy updates |
| `omafaze uninstall [--keep-data]` | Restore stock PAM/SDDM/Omarchy setup (optionally retaining your Rust gallery) |

---

## Troubleshooting

- **Wrong camera or none detected:** Run `omafaze cameras` and pin a node explicitly via `omafaze set device /dev/videoN` (or a stable `/dev/v4l/by-id/...` path).
- **IR camera never sees your face:** Run `omafaze emitter`. Many Dell, Lenovo, and HP IR cameras keep the emitter off until initialized:
  ```sh
  omarchy pkg aur add linux-enable-ir-emitter
  sudo linux-enable-ir-emitter configure
  ```
- **Recognized in `test` but fails to unlock:** `omafaze test` prints per-frame scores and attention status. Re-enroll in your usual seating angle, or test with `omafaze set attention off` if glasses glare hides your pupils.
- **Lock screen plugin recovery (works from TTY `Ctrl+Alt+F3`):**
  ```sh
  omarchy plugin disable io.github.palprateek.omafaze
  omarchy plugin enable omarchy.lock
  omarchy plugin enable omarchy.polkit
  omarchy restart shell
  ```
- **Login screen (SDDM) recovery:** `sudo rm -f /etc/sddm.conf.d/20-omafaze.conf` restores Omarchy's stock greeter theme immediately.
- **Testing on new hardware?** Help expand camera coverage by [opening a camera report](https://github.com/palprateek/omafaze/issues) with your laptop/camera model and `omafaze cameras` + `omafaze doctor` output.

## Updates & removal

- **Omarchy updates:** A post-update hook (`~/.config/omarchy/hooks/post-update.d/omafaze`) runs `omafaze doctor --after-update` and rebuilds the plugin against new Omarchy QML files. If the plugin ever fails to load, Omafaze automatically restores Omarchy's stock lock screen and polkit dialog so you are never locked out.
- **Remove a marketplace-only checkout:** If you only added the repository via `omarchy plugin add`, use `omarchy plugin remove io.github.palprateek.omafaze`.
- **Uninstall cleanly:**
  ```sh
  omafaze uninstall --keep-data   # omit --keep-data to delete Rust enrollments too
  sudo pacman -R omafaze
  ```

---

## Files

| Path | Contents |
| --- | --- |
| `/usr/bin/omafaze` | CLI, setup/rollback manager, and Quickshell plugin builder |
| `/usr/lib/omafaze/` | `omafaze-engine` (broker/scanner), `omafaze-pam`, and `pam_omafaze.so` |
| `/usr/share/omafaze/` | Checksummed models, plugin patch assets, PAM templates, and defaults |
| `/usr/share/sddm/themes/omafaze/` | SDDM greeter assets (`20-omafaze.conf` drop-in when `login=on`) |
| `/etc/omafaze/config` | Active key-value configuration |
| `/var/lib/omafaze/rust/` | Encrypted/root-owned enrolled template storage |
| `/var/lib/omafaze/rust-install/` | Managed setup state and PAM backups |
| `~/.config/omarchy/plugins/io.github.palprateek.omafaze/` | Locally built Quickshell lock & polkit plugin |

## Source layout

| Directory | Contents |
| --- | --- |
| [`crates/omafaze/`](crates/omafaze/) | Native Rust CLI, lifecycle transaction, diagnostics, and Quickshell plugin builder |
| [`crates/omafaze-pam/`](crates/omafaze-pam/) | Deny-only `pam_exec` helper and terminal prompt handler |
| [`crates/runtime/`](crates/runtime/) | Core workspace: [`faceid-engine`](crates/runtime/crates/faceid-engine/), [`faceid-core`](crates/runtime/crates/faceid-core/), and [`faceid-pam-module`](crates/runtime/crates/faceid-pam-module/) |
| [`crates/candidate-scanner/`](crates/candidate-scanner/) | Fast verification pipeline & camera integration built on `crates/original-*` |
| [`integration/`](integration/) | systemd units, PAM templates, polkit policy, desktop entry, and Quickshell/SDDM UI |
| [`packaging/`](packaging/) | Offline Arch `PKGBUILD`, model SHA-256 pins, staging, and verification scripts |
| [`docs/`](docs/) | Benchmark tables, source provenance, and UI screenshots |

## Credits

Based on [omaFace](https://github.com/L0adn9/omaface) by **L0adn9** (MIT), which established the UX, command contract, and Omarchy integration design, built on [Omarchy](https://github.com/basecamp/omarchy) (MIT). Packaged runtime models are from **OpenCV Zoo** ([YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · MIT, [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) · Apache-2.0), **Minivision / yakhyo** ([Silent-Face](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) & ONNX exports · Apache-2.0), **Google MediaPipe** (Iris · Apache-2.0, Face Landmarker · Apache-2.0), and **yakhyo/gaze-estimation** (MobileOne-S0 · MIT).

See [LICENSE](LICENSE), [NOTICE](NOTICE), [docs/provenance.md](docs/provenance.md), and [packaging/models/SOURCES](packaging/models/SOURCES).

Omarchy is a registered trademark of 37signals LLC. Omafaze is an independent community project.
