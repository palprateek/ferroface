# Port provenance

- `crates/omaface/src/plugin_port/profiles.json`, the original builder
  contract, CLI test fixtures, README structure, and the UI imagery in
  [`docs/images/`](images/) are derived from
  [omaFace `3da6ed3`](https://github.com/L0adn9/omaface/tree/3da6ed3b3fca59d735289890d067d6a9498dead8),
  MIT, copyright 2026 L0adn9. See [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE).
- The Rust builder's exact-match/staging approach and SHA-256 crate selection
  are adapted from `better_face/crates/faceid-plugin-build/src/main.rs`
  (`678e66d`), MIT, copyright 2026 Prateek:

  > Permission is hereby granted, free of charge, to any person obtaining a copy
  > of this software and associated documentation files (the "Software"), to deal
  > in the Software without restriction, including without limitation the rights
  > to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  > copies of the Software, and to permit persons to whom the Software is
  > furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all
  > copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  > FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  > AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  > LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  > OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  > SOFTWARE.
- [`crates/runtime/`](../crates/runtime/) contains a source snapshot of the donor's Cargo
  workspace. Its adjacent license and notice are retained.
- [`integration/assets/`](../integration/assets/) retains omaFace's plugin and
  SDDM/launcher assets. See the original [`NOTICE`](../NOTICE) for Omarchy
  attribution; the staged greeter's password caption follows the donor's
  design. [`crates/omaface-pam/`](../crates/omaface-pam/) adapts the original executable's
  protocol and the donor's password and session checks.
- The [`candidate-scanner`](../crates/candidate-scanner/) and
  `original-*` crates come from the separate omaFace Rust port at
  `8b9223b`, which uses the original omaFace C++ scanner at `3da6ed3`
  as its behavior reference. Their model hashes are recorded in
  [`SHA256SUMS.candidate`](../packaging/models/SHA256SUMS.candidate).
