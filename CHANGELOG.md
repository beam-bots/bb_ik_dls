<!--
SPDX-FileCopyrightText: 2025 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Change Log

All notable changes to this project will be documented in this file.
See [Conventional Commits](Https://conventionalcommits.org) for commit guidelines.

<!-- changelog -->

## [v0.7.1](https://github.com/beam-bots/bb_ik_dls/compare/v0.7.0...v0.7.1) (2026-12-09)




### Improvements:

* declare `BB.Motion.Tracker` on `BB.IK.DLS.Tracker` (#147) by James Harton

## [v0.7.0](https://github.com/beam-bots/bb_ik_dls/compare/v0.6.1...v0.7.0) (2026-12-02)
### Breaking Changes:

* installer notice, stale doc examples, and `Tracker.update_target/2` return (#146) by James Harton



## [v0.6.1](https://github.com/beam-bots/bb_ik_dls/compare/v0.6.0...v0.6.1) (2026-10-12)




### Bug Fixes:

* follow core's actuator command delivery unification (#106) by James Harton

## [v0.6.0](https://github.com/beam-bots/bb_ik_dls/compare/v0.5.0...v0.6.0) (2026-08-22)
### Breaking Changes:

* match bb's synchronous `set_position` changes (#86) by James Harton



## [v0.5.0](https://github.com/beam-bots/bb_ik_dls/compare/v0.4.2...v0.5.0) (2026-08-04)
### Breaking Changes:

* solve chains containing multi-DoF joints (#75) by James Harton



## [v0.4.2](https://github.com/beam-bots/bb_ik_dls/compare/v0.4.1...v0.4.2) (2026-08-03)




### Improvements:

* drive the tracking loop from `BB.Loop` (#73) by James Harton

## [v0.4.1](https://github.com/beam-bots/bb_ik_dls/compare/v0.4.0...v0.4.1) (2026-06-26)




### Improvements:

* use bb's analytical Jacobian instead of finite differences (#52) by James Harton

## [v0.4.0](https://github.com/beam-bots/bb_ik_dls/compare/v0.3.3...v0.4.0) (2026-05-28)




### Features:

* add `bb_ik_dls.install` igniter task (#26) by James Harton

## [v0.3.3](https://github.com/beam-bots/bb_ik_dls/compare/v0.3.2...v0.3.3) (2026-05-17)




## [v0.3.2](https://github.com/beam-bots/bb_ik_dls/compare/v0.3.1...v0.3.2) (2026-05-14)




### Bug Fixes:

* respect joint limits during DLS iteration (#24) by James Harton

## [v0.3.1](https://github.com/beam-bots/bb_ik_dls/compare/v0.3.0...v0.3.1) (2026-01-04)




### Improvements:

* update for bb 0.12 command API and add bb_dep helper (#2) by James Harton

## [v0.3.0](https://github.com/beam-bots/bb_ik_dls/compare/v0.2.0...v0.3.0) (2025-12-30)




### Features:

* add collision checking option to IK solver (#1) by James Harton


## [v0.2.0](https://github.com/beam-bots/bb_ik_dls/compare/v0.1.0...v0.2.0) (2025-12-29)



### Features:

* implement Damped Least Squares IK solver
