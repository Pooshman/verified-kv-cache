# What has actually been checked

Observed October 24, 2026. These are environment and example checks. They do not establish a verified KV manager. The Cortex checks were rerun against the reorganized checkout on the same date; the results below remained unchanged.

| Check | Observed result | What it establishes |
|---|---|---|
| Mac `bash scripts/check-host.sh` | Rust format, check, and clippy passed on Apple Silicon. | CPU scaffold builds with pinned Rust 1.98.0. |
| Cortex host check | Rust format, check, and clippy passed. | The same scaffold builds on Linux. |
| Cortex `bash scripts/check-gpu.sh` | RTX 4060 Laptop GPU; driver API 13020; VMM supported; minimum page 2,097,152 bytes. | CUDA driver access and queried VMM capability. No page allocation or attention execution. |
| Cortex Flux positive example | Five functions checked; zero trusted; zero ignored. | Concrete length fields and declared numeric contracts accepted in `proofs/lengths.rs`. |
| Cortex Flux negative control | Rejected with `E0999`, refinement type error, and an unproved postcondition. Script returned success only after recognizing that diagnostic. | The checker rejects the declared wrong length; this is not a missing-tool/compiler failure. |

Flux source is pinned at `1b04d5e6f8247766cfb0f9c6040c2944eb9c87c4`, reporting `flux 1b04d5e6f8 (2026-10-23)`. Its compiler is nightly-2026-10-22. Z3 reports 5.3.1. Download digests are enforced in `scripts/setup-flux.sh`.

The first negative-control detector expected an older diagnostic spelling. Flux correctly rejected the example, but the script refused to count it until its diagnostic recognition was corrected for this pinned version. The final check passes with the explicit `E0999` refinement diagnostic and postcondition text.

Not yet implemented or proved: physical-page ownership wrapper; real mapped-prefix invariant; page clearing/reuse lifecycle; GPU completion lifetimes; failure recovery; page-identity conservation; engine integration; correctness/performance evaluation. The open GitHub issues own this work.

The Flux type/operation sketches in the design walkthrough are proposed. Only the executable files explicitly named above were checked. GitHub confirmed active Write access for `abdulaziz1928` and no pending invitation on October 24, 2026. His RTX 5080 home server is user-reported; its OS, driver, VMM capability, and onboarding checks remain unverified. Purush's DSMLP application reached the confirmation page on October 24, 2026; allocation and GPU access remain pending. No GitHub Projects board, hosted CI, or self-hosted runner was configured.

## Repository reorganization checks

Measured on the Mac, October 24, 2026:

| Command | Observed result | Limit |
|---|---|---|
| `bash scripts/check-host.sh` | rustfmt, Cargo check, and Clippy passed for the reorganized checkout. | No Rust source or existing check script changed. No GPU workload ran. |
| `python3 scripts/check-docs.py` | All repository-owned Markdown destinations and anchors passed; SVG parsed; both proposal hashes matched. | No external URL crawl or rendered layout check. |
| `python3 scripts/check-docs.py --self-test` | Valid links and duplicate headings passed; missing file and missing anchor were detected; fenced example was ignored. | Small regression fixtures for the local checker. |
| `git diff --check main` | No whitespace errors. | Source formatting check only. |

The frozen proposal SHA-256 remains `e04572ff25c49e8d73a735460cf433e362f3197b54063e8e59834a38befc06f3` at both the canonical research path and legacy compatibility path. Rust, Cargo, CUDA dependency, Flux source, solver digests, and existing script pins were preserved. No hosted workflow or runner was added.

## Link and visual checks

Measured October 24, 2026: 41 public research/documentation destinations returned HTTP 200. The old Microsoft-hosted writing-slides PDF returned HTTP 403 to the direct checker; its citation now uses the author's accessible resource page, which returned HTTP 200. Repository issue and milestone destinations were checked through the authenticated GitHub API. Course submission and DSMLP form links remain authenticated-source references from the earlier source review; this migration did not resubmit either form.

GitHub's Markdown API accepted and rendered the README to HTML, retaining the architecture image reference. The SVG was rendered with macOS Quick Look and visually inspected: labels and arrows are readable without clipping. The Cortex personal browser was signed out of GitHub, so it could not display the private repository README; authenticated GitHub web-layout inspection remains unverified. A local preview attempt was refused by the managed browser with `unsupported_destination`; that path was stopped. No website-layout claim is inferred from source checks or the Markdown API.
