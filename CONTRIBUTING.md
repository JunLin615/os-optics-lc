# Contributing

How to set up, test and structure a change is in the README
([Test from source](README.md#test-from-source), [Development](README.md#development)); releases and the documentation
rules are in [RELEASING.md](RELEASING.md). This file holds the CI policy.

Owner-authorized Developers can [decide architecture and technical versions](AGENTS.md#developer-authority)
and [manage issues within their assignment](AGENTS.md#github-issues) without further approval.
Release numbering and publication require separate authorization.

## CI policy and budget

Choose any useful checks, including none. An authorized Developer can merge their own focused PR
when Git can combine the branches. Resolve actual conflicts. A moving base alone requires no update,
review or rerun. Report known failures honestly. Fix new defects that prevent the requested result
and file useful follow-ups separately. Finish at the confirmed merge without waiting on CI.
External contributions retain maintainer review. Publication needs separate authorization.

### What runs when

Request a run in Actions by choosing a workflow and the branch to check. For example,
`gh workflow run ci.yml --ref my-branch` checks that ref. The result is advisory. Use heavy suites
for owner-requested inspections and release qualification. Reuse relevant evidence and run focused examples locally as needed.

Select `engine-main`, `library`, `full`. For example, add `-f suite=library` to the dispatch command.

| Suite | `test` (library without os-optics, build) | `engine` (full suite with os-optics) |
| --- | --- | --- |
| `engine-main` (default) | none | os-optics `main` on 3.13 |
| `library` | 3.11, 3.13 | none |
| `full` | 3.11, 3.13 | pinned commit on 3.11 and 3.13, os-optics `main` on 3.13 |

Every entry of the engine job requires the `engine_jones` and `engine_subpixel` tests to run, and writes the sub-pixel
comparison figures to its step summary. `gate` passes only when every entry the suite selected ran and succeeded.
There is no weekly probe or automatic landing run.

### Changing CI

Preserve adapter and numerical comparisons as selectable tools.

### Measuring and drift

[Earlier CI measurements and selection rules](https://github.com/JunLin615/os-optics-lc/blob/a87a8e4850f2f79a6b4b8062bef48275ef3bd813/CONTRIBUTING.md) are available for reference.

### Local runs

Choose a focused check from [Test from source](README.md#test-from-source). Keep published compatibility claims separate from source development.
