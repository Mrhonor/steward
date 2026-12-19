---
kind: upgrade-guide
description: "The default Steward benchmark split changes to v2, which assigns new indices and reserves more tasks for evaluation."
---

# Steward benchmark indices change in v2

English | [中文](guide.zh.md)

## Change

The published Steward catalog and installations with `config/benchmark-splits.v2.json` now use v2 for `--split` and the console. An index from v1 can select a different task or no longer exist. For example, MetaWorld's `bin-picking-v3` moves from train index 25 to test index 0. Installations with only the v1 file keep using v1.

## Migration

1. To replay a v1 experiment, add `--split-version v1` to both `steward benchmark list --split train` and the corresponding `steward up` command. Check that `manifestSha256` matches the saved result.
2. To migrate, run `steward benchmark list --split test --benchmark metaworld --split-version v2` with the desired split and collection. Match the old scenario and parameters to the new row before using its index. Refresh the console catalog before selecting a scene.
3. Check any previous training examples against the new test set before reporting a held-out score. Changing the split does not remove tasks already used to train a model.
