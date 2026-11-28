# Build and verify the Arch package

Build as an ordinary user on x86_64 Arch Linux. Install `base-devel`, `rust`
(or use a compatible rustup toolchain), `clang`, `desktop-file-utils`,
`libxml2`, and `curl`. The package declares its runtime dependencies,
including `onnxruntime-cpu`. To install missing dependencies separately, use
the Arch package manager.

From the repository root, populate the model and Cargo caches:

```sh
export OMAFAZE_SOURCE_ROOT="$PWD"
export OMAFAZE_MODEL_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/omafaze/models"
bash packaging/fetch-models.sh --candidate "$OMAFAZE_MODEL_DIR"

cargo fetch --locked --manifest-path crates/omafaze/Cargo.toml
cargo fetch --locked --manifest-path crates/omafaze-pam/Cargo.toml
cargo fetch --locked --manifest-path crates/runtime/Cargo.toml
```

You can also point `OMAFAZE_MODEL_DIR` at an existing cache containing the
seven [pinned models](models/SOURCES). The downloader and the offline stage
both check their SHA-256 digests. Model binaries are stored outside Git.

## Build and check

```sh
work=$(mktemp -d)
cp packaging/PKGBUILD "$work/"
BUILDDIR="$work/build" PKGDEST="$work" makepkg -D "$work" --nosign

package="$work/omafaze-0.1.0-11-x86_64.pkg.tar.zst"
pacman -Qip "$package"
check=$(mktemp -d)
bsdtar -xf "$package" -C "$check" usr
bash packaging/verify-stage.sh "$check" release
sha256sum "$package"
```

For a local build with rustup, use `makepkg -d` if pacman reports only `rust`
as missing even though `cargo` and `rustc` are available. To stage without
creating an archive, run
`bash packaging/stage.sh release "$(mktemp -d)" "$OMAFAZE_MODEL_DIR"`.
Neither command activates services or modifies PAM.

Run the Rust test suites:

```sh
cargo test --locked --manifest-path crates/omafaze/Cargo.toml
cargo test --locked --manifest-path crates/omafaze-pam/Cargo.toml
cargo test --locked --workspace --manifest-path crates/runtime/Cargo.toml --features omafaze-compat
```

With Bubblewrap and cached Arch archives for `onnxruntime-cpu` and `cpuinfo`
(including their adjacent `.sig` files), optionally run
`bash packaging/smoke-test.sh "$check" "$ort_archive" "$cpuinfo_archive"`.
It verifies those signatures and loads the packaged scanner models with no camera,
network, desktop session, or enrollment.

## Local installation and distribution

Install your locally built archive with `sudo pacman -U "$package"`. Run
`omafaze setup --dry-run` and `omafaze setup` as the desktop user. Verify
recognition, password fallback, and rollback on the target host before
relying on face authentication.

For distribution, use `makepkg --sign` or
`gpg --detach-sign "$package"` with the distributor's key. Publish the
archive, detached signature, and SHA-256 checksum together. The archive
includes the model licenses and pinned Rust dependency notices under
`/usr/share/licenses/omafaze/`. Refresh `THIRD-PARTY-RUST` when the
packaged dependency graph changes.

## Switching from omaFace

Run `omaface uninstall --keep-data` with the old CLI before removing its
package and installing Omafaze. Run `omafaze setup` and `omafaze enroll` to use
the new gallery. Existing omaFace templates and settings are not imported.

To switch back, run `omafaze uninstall --keep-data`, remove the `omafaze`
package, and reinstall a trusted copy of your previous installation. Each
product keeps its own gallery.

## AUR packaging

Ready-to-publish AUR package definitions live under `packaging/aur/`:

- `packaging/aur/omafaze-bin/` repackages the signed `x86_64` GitHub release
  archive with `makepkg` (no Rust/Clang build required for installers).
- `packaging/aur/omafaze/` builds cleanly from the tagged GitHub source tarball
  and the seven pinned upstream model URLs.

After refreshing either directory or bumping `pkgrel`, regenerate `.SRCINFO`
with `makepkg --printsrcinfo > .SRCINFO` before pushing to an AUR repository
remote (`ssh://aur@aur.archlinux.org/<pkgbase>.git`).
