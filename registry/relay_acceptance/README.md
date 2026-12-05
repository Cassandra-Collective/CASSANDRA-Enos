# Relay acceptance records

One JSON file per run of the relay acceptance test on Colab, written by
`enos relay accept` and committed by a member. See
[docs/RELAY_ACCEPTANCE.md](../../docs/RELAY_ACCEPTANCE.md).

`enos train` reads this folder before it starts a gate run (FR-RLY-18). A gate
run starts only if a record here passed on GPUs with the four-segment relay
within the tolerance, for the commit in use or an earlier one with no later
change under `src/`, in `uv.lock`, or in the parts of `pyproject.toml` that
decide what is installed and built. A relay on mixed GPU types is not required
since 5 December 2026; a record that has one outside the tolerance does not
pass.

A segment of a gate run may train with `torch.compile` only if a record here
also has a compiled run and a compiled relay, both within the tolerance. That
is checked at every compiled segment, not only at the run's first.

No record is here yet: the test has not been run. A record made on a CPU, as
the one CI makes, never lets a gate run start and does not belong here.
