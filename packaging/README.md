# Build and verify the Arch package

Build as an ordinary user on x86_64 Arch Linux. Install `base-devel`, `rust`
(or use a compatible rustup toolchain), `clang`, `desktop-file-utils`,
`libxml2`, and `curl`. The package declares its runtime dependencies,
including `onnxruntime-cpu`. To install missing dependencies separately, use
the Arch package manager.

From the repository root, populate the model and Cargo caches:

```sh
export OMAFACE_SOURCE_ROOT="$PWD"
export OMAFACE_MODEL_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/omaface-rust/models"
bash packaging/fetch-models.sh --candidate "$OMAFACE_MODEL_DIR"

cargo fetch --locked --manifest-path crates/omaface/Cargo.toml
cargo fetch --locked --manifest-path crates/omaface-pam/Cargo.toml
cargo fetch --locked --manifest-path crates/runtime/Cargo.toml
```

You can also point `OMAFACE_MODEL_DIR` at an existing cache containing the
seven [pinned models](models/SOURCES). The downloader and the offline stage
both check their SHA-256 digests. Model binaries are stored outside Git.

## Build and check

```sh
work=$(mktemp -d)
cp packaging/PKGBUILD "$work/"
BUILDDIR="$work/build" PKGDEST="$work" makepkg -D "$work" --nosign

package="$work/omaface-rust-0.1.0-8-x86_64.pkg.tar.zst"
pacman -Qip "$package"
check=$(mktemp -d)
bsdtar -xf "$package" -C "$check" usr
bash packaging/verify-stage.sh "$check" release
sha256sum "$package"
```

For a local build with rustup, use `makepkg -d` if pacman reports only `rust`
as missing even though `cargo` and `rustc` are available. To stage without
creating an archive, run
`bash packaging/stage.sh release "$(mktemp -d)" "$OMAFACE_MODEL_DIR"`.
Neither command activates services or modifies PAM.

Run the Rust test suites:

```sh
cargo test --locked --manifest-path crates/omaface/Cargo.toml
cargo test --locked --manifest-path crates/omaface-pam/Cargo.toml
cargo test --locked --workspace --manifest-path crates/runtime/Cargo.toml --features omaface-compat
```

With Bubblewrap and cached Arch archives for `onnxruntime-cpu` and `cpuinfo`
(including their adjacent `.sig` files), optionally run
`bash packaging/smoke-test.sh "$check" "$ort_archive" "$cpuinfo_archive"`.
It verifies those signatures and runs synthetic inference with no camera,
network, desktop session, or enrollment.

## Local installation and distribution

Install your locally built archive with `sudo pacman -U "$package"`. Run
`omaface setup --dry-run` and `omaface setup` as the desktop user. Verify
recognition, password fallback, and rollback on the target host before
relying on face authentication.

For distribution, use `makepkg --sign` or
`gpg --detach-sign "$package"` with the distributor's key. Publish the
archive, detached signature, and SHA-256 checksum together. The archive
includes the model licenses and pinned Rust dependency notices under
`/usr/share/licenses/omaface-rust/`. Refresh `THIRD-PARTY-RUST` when the
packaged dependency graph changes.

## Candidate gallery and rollback

The package enables `candidate-scanner`. The
standard `omaface enroll`, `test`, `rename`, and `remove` commands operate on
its separate gallery; the existing `0.1.0-6` templates are not imported.
Use password authentication until fresh candidate enrollment is complete.

If you already have a trusted `0.1.0-6` archive, you can roll back while
retaining the previous gallery by reinstalling it without running
`omaface uninstall`. The older engine ignores the candidate gallery.
