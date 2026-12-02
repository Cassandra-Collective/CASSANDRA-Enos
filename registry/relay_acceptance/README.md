# Relay acceptance records

One JSON file per run of the relay acceptance test on Colab, written by
`enos relay accept` and committed by a member. See
[docs/RELAY_ACCEPTANCE.md](../../docs/RELAY_ACCEPTANCE.md).

`enos train` reads this folder before it starts a gate run (FR-RLY-18). A gate
run starts only if a record here passed on GPUs with both relays within the
tolerance, for the commit in use or an earlier one with no later change under
`src/`, in `uv.lock`, or in the parts of `pyproject.toml` that decide what is installed and built.

No record is here yet: the test has not been run. A record made on a CPU, as
the one CI makes, never lets a gate run start and does not belong here.
