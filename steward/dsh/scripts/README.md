# Inspect the Universal tool request

English | [中文](README.zh.md)

Run the check from `steward/` after building DSH and installing the `ego` profile with `@steward/dsh-bundle-ego`. Set `DSH_HOME` to the prepared robot profile home. Use the same checkout and model configuration as the benchmark. The optional CI image prepares this home in [node.sh](../../ci/node.sh).

```sh
python -I -B dsh/scripts/check_universal_tools.py --profile-dir "$DSH_HOME" --explicit
```

The check copies the profile to a temporary directory and launches the installed DSH CLI with the [benchmark driver's patch](../../rsi/src/steward_rsi/bench_driver.py). A loopback server advertises the requested Ego capabilities and captures the provider's first tool array. It returns an error before any model turn. The check supplies an offline key and needs no simulator, accelerator or model account.

Omit `--explicit` to check all four combinations. Select `--ordinary` for a robot without waypoint support. Add `--locate` to either single-body option for point segmentation. Add `--discover` to omit `STEWARD_EGO_ENGINE` from DSH and rely on `/ego/control`.

| Robot | Without localization | With `ego_locate` |
| --- | ---: | ---: |
| Native skills and online Python | 29 | 30 |
| Also supports explicit waypoints | 32 | 33 |

Each output line contains the capabilities, ordered names, count and SHA-256 of the ordered tool definitions. Add `--definitions` to include the names, descriptions and input schemas sent to DeepSeek. The report excludes prompts, credentials and session data. The digest uses compact UTF-8 JSON with sorted object keys and preserves array order.

The check exits unsuccessfully for missing, duplicate, extra, reordered or changed tools. Review intentional changes against the [agentic snapshots](../../experiments/agentic/check_request.py) before updating the expected digests. Run the following tests without a built profile.

```sh
python -I -B dsh/test/test_universal_tools.py
```
