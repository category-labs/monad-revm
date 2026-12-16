# Changelog

Notable changes beginning with `monad-revm` 0.5.0 are documented in this file.

## [Unreleased]

### Added

- Added MIP-18 `CALLSTACKDEPTH` and `CALLERN` with 2-gas pricing and caller tracking
  across calls and contract creation, enabled only on `MonadNext`.
- Added MIP-7 `EXTENSION` decoding on `MonadNext`, with invalid-selector handling and
  unchanged jump-destination analysis.
- Added the `monad-fixtures` CLI for replaying Monad Eight and Nine blockchain JSON fixtures,
  checking execution commitments and final state, and reporting passed, failed, and unsupported
  cases in text or JSON.

### Fixed

- Accept zero-value staking delegations for any validator ID without accessing staking state.
- Emit staking delegation events before validator status changes for delegation,
  validator registration, and reward compounding.
- Report the full transaction gas limit for receipt and block accounting while retaining
  execution consumption for estimation and gas reports. System-call gas accounting is unchanged.
- Aborted staking execution on database read, write, and transfer failures while preserving
  the original database error. Failed state access can no longer be caught by a calling contract
  or committed as a reverted transaction.
- Added a fatal-error channel for custom staking storage adapters, separate from catchable
  staking contract errors.
- Execute empty code without precompile gas charges when EIP-7702 delegates to an Ethereum
  precompile, including top-level calls, all CALL instructions, and custom precompile providers.
- Reject transaction execution that violates reserve balances while retaining fees, sender nonce,
  and EIP-7702 authorizations. Preserved synthetic calls defer enforcement to their enclosing
  transaction.
- Adjudicate reserve rejection before root inspector end callbacks so traces observe the failed
  frame and inspectors observe rolled-back execution state.
- Match staking input consumption with the execution client, rejecting trailing bytes while
  preserving permissive fixed-value decoding and sequential validator-registration tails.
- Match the execution client's staking precompile output: the non-payable error now reads
  `value is nonzero`, and an out-of-gas result returns empty output.

### Changed

- Require custom `MonadJournalTr` implementations to record frame callers with
  `set_call_frame_sender` and expose them through `call_frame_sender` for MIP-18.
- Expose reserve rejection as `MonadHaltReason::ReserveBalanceViolation`, with Ethereum halts
  wrapped in `MonadHaltReason::Ethereum`. Execution results now use this Monad halt-reason type.
- Require `MonadJournalTr` implementations to support execution checkpoints that preserve call
  depth via `checkpoint_execution`, `commit_execution`, and `revert_execution`.
- Construct `MonadHandler` via `new` or `Default` to initialize transaction outcome state.

## [0.8.0] - 2026-09-09

### Changed

- Updated the public integration surface from `revm` 42.0.1 and `revm-interpreter` 42.0.0 to
  version 43.0.0 of both crates. Downstream crates must update their REVM types in lockstep
  because types from REVM 42 and 43 are not interchangeable.
- Updated the compatibility table, installation examples, and immutable release references
  for `monad-revm` 0.8.0.

## [0.7.0] - 2026-08-25

### Added

- Added the `MonadTen` hardfork with MIP-8 page-level storage warming and SSTORE gas accounting,
  including call-frame rollback and EIP-2930 access-list behavior.
- Scheduled `MonadTen` on mainnet for 2026-09-02 14:30 UTC.
- Scheduled `MonadTen` on testnet for 2026-08-12 14:30 UTC.

### Changed

- Changed the default Monad hardfork from `MonadNine` to `MonadTen`; chain-aware execution still
  resolves the active hardfork from the configured network timestamp.
- Moved `MonadNext` after `MonadTen` in hardfork ordering; both remain unscheduled and use Osaka
  as their Ethereum foundation.
- Preserved the full Monad hardfork identity across nested frames when multiple Monad hardforks
  map to the same Ethereum runtime spec.

## [0.6.0] - 2026-08-14

### Added

- Added transaction-level regressions for exact-once fee and nonce accounting, reserve tracking
  across the initial value transfer, and delegated native-precompile calls created by an EIP-7702
  authorization in the same transaction.
- Expanded CI across the complete feature surface, including `serde` and `memory_limit` on a
  bare-metal `no_std` target, and added a crate publication dry run for pull requests.

### Changed

- Updated the public integration surface from REVM 41 to `revm` 42.0.1 and
  `revm-interpreter` 42.0.0. Downstream crates must update their REVM types in lockstep because
  types from REVM 41 and 42 are not interchangeable.
- Adopted REVM 42's validation, transaction-level `GasTracker`, runtime checkpoint, and fallible
  refund lifecycle while retaining Monad's full gas-limit charging and zero-refund behavior.
- Delegated initial frame construction to REVM so memory, EIP-7702, checkpoint, and runtime
  out-of-gas behavior continue to follow upstream changes. Monad now applies only its required
  delegated native-precompile address selection after upstream frame construction.
- Added the REVM 42 configuration surface while keeping Amsterdam EIP-2780 and EIP-8037 disabled
  for `MonadEight`, `MonadNine`, and `MonadNext`.

### Fixed

- Kept Monad caller fee deduction and call nonce advancement in the single REVM 42 validation
  hook, avoiding duplicate accounting during pre-execution.
- Preserved rejection of EIP-7702 delegated calls into the staking and reserve-balance
  precompiles, including delegations installed by the current transaction.
- Initialized reserve-balance tracking after authorization processing and before the initial
  value transfer, so same-transaction sender delegation and the transfer are both observed.
- Updated reserve-tracker rollback bookkeeping for REVM 42's expanded code-change journal entry.

## [0.5.1] - 2026-08-06

### Changed

- Restored the MIT license used through `0.4.0`. The `0.5.0` crates.io release remains available
  under GPL-3.0-only according to its published package metadata.

### Fixed

- Made staking validator-set bit operations portable to 32-bit targets by using a
  target-sized, bounded shift count.
- Added bare-metal CI coverage for the default `no_std` library configuration and the
  `memory_limit` feature.

## [0.5.0] - 2026-08-06

### Added

- Added mainnet and testnet hardfork schedule lookup for `MonadEight` and `MonadNine`.
- Added `no_std` support when the default `std` feature is disabled.

### Changed

- Relicensed the crate from MIT to GPL-3.0-only, matching the Monad repository.
- Updated the public integration surface to REVM 41.
- Selected Monad instructions, precompiles, warm addresses, and memory limits for each call frame.
- Enforced MonadNine's 8 MiB pooled memory cap against configured execution limits.
- Preserved and rebased reserve-balance tracking for synthetic transactions and replacement state.

### Fixed

- Restored the parent frame's Monad behavior after nested calls and immediate precompile results.
- Reverted preserved reserve-balance tracker mutations when synthetic execution fails.

[0.8.0]: https://github.com/category-labs/monad-revm/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/category-labs/monad-revm/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/category-labs/monad-revm/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/category-labs/monad-revm/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/category-labs/monad-revm/compare/v0.4.0...v0.5.0
