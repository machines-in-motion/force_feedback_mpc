# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.0] - 2026-12-01

### Fix

- Soft contact: with the contact off, the force derivative and its partial
  derivatives are zero, instead of the values of the data's last calc with
  the contact on.

## [1.0.2] - 2026-12-01

### Fix

- Fix DAMSoftContactAbstractAugmentedFwdDynamics gains size checks.

## [1.0.1] - 2026-04-17

### Fix

- Fix compatibility with crocoddyl 3.1.0 from crocoddyl 3.0.1.
- Fix compatibility with pinocchio 4
- Drop CMake submodule
- Nix: update to flakoboros

### Add

- Add pre-commits.
- Add nix CI with gepetto/nix and github actions.
- Add initial description: Optimal control tools to achieve force feedback in MPC.

[Unreleased]: https://github.com/machines-in-motion/force_feedback_mpc/compare/91ca949cc7b71f9e796983d114c4d7f4b17f1270...HEAD
