# Read-only RS485 first-contact diagnostic

`tools.rs485_first_contact` implements the communications portion of
[hardware checklist Gate 1](resident_hil_hardware_checklist.md). It is a
standalone Linux tool, independent of `RS485Bus`, serial-service startup,
bridge and controller construction. **The wiring hold remains in force.**
Its implementation and offline tests authorize no physical port opening.

For a later bench session, Gate 0 requires the user's repaired-wiring
confirmation and separate explicit read-only authorization. The CLI requires
both corresponding attestations (`--wiring-repaired`,
`--read-only-authorized`); flags record an existing grant and cannot create one.
No real-port command is part of the current offline task.

The tool requires an explicit `--port` and a new external `--json` evidence
path. Defaults are yaw 1, pitch A 2, pitch B 3; change these individually with
`--yaw-address`, `--pitch-a-address`, `--pitch-b-address` to match the assembled
inventory. All three roles remain required and must have distinct individual
addresses in the conservative 1..247 range. There is no pitch-only, broadcast,
group, payload, or arbitrary-command option.

The only dispatchable requests are individually addressed F1 status, 31
48-bit signed encoder addition, 33 32-bit signed step count, and 3E unsigned
stall flag (00 clear / 01 stalled). A 01 is retained and fails readiness; unknown
flags fail. There is no 3D stall-clear write. Dispatch
rejects all other function bytes, payloads, non-integer/reserved addresses and
addresses absent from the inventory before any channel access. Opening,
closing and fault handling send no protocol commands. In particular there is
no enable, F6/F7 stop, parameter write, homing, zeroing or motion command.

Before opening, a `/proc` descriptor scan rejects existing holders of the
same character device, including aliases and legacy owners without locks.
Incomplete descriptor visibility fails closed; use a bench-approved account
with full process visibility. The opened device receives a nonblocking
exclusive `flock` and Linux `TIOCEXCL`, followed by a second descriptor scan
to detect owners racing the open. No process or service is stopped. Both locks
remain held until close; terminal settings are restored and exclusivity is
released even on errors. Ordinary subsequent opens fail while the diagnostic
owns the device. Administrative processes capable of bypassing kernel
exclusivity must still obey the bench's single-owner rule.

Defaults: three rounds, 100 ms per transaction, 10 s session deadline.
`--rounds` permits 2..100, `--timeout` .001..2 seconds, `--duration` .01..60
seconds; all are finite. Read/write waits, drain size and accumulated reply
bytes are bounded. A short total budget leaves untested roles failed and
incomplete. No hidden retry turns a failed attempt into a pass.

Each round reads every motor and each allowlisted function independently.
Every attempt retains transmitted/request bytes, pre-request stale bytes,
received chunks and host-monotonic timestamps, decoded values, and errors.
Write-completion timestamps mean host write return, not independently measured
wire completion. The full reply window is inspected: missing, corrupt,
wrong-address/function, truncated, duplicate/extra or stale replies fail the
attempt. Any failed or incomplete attempt fails that address and the overall
result. F1 must report stopped (1); moving/unknown status fails. Signed encoder
and step counts remain raw, without zeroing or calibration assumptions.

MKS replies have no transaction nonce. Input is drained and retained before
each request, and no previous reply is reused; delayed exact matching bytes
arriving in a later matching request window cannot be distinguished by this
protocol. Physical timing, firmware behavior, feedback plausibility, observed
absence of movement, and the user's all-motors-answer confirmation remain
separate Gate 1 requirements. A communications PASS never grants motion or
certifies the hardware gate.

The CLI returns 0 only for all-address communications PASS, 1 for an observed
failure/refused owner, and argparse failure for missing attestations or invalid
limits. JSON records per-role results even if ownership prevents opening;
stdout gives a human summary. Existing evidence files are never overwritten.
Report provenance contains source and inventory SHA-256, host/Python identity,
UTC start and local monotonic clock semantics. No learned model or plant runs.

Offline verification (no real ports):

```bash
nice -n 10 /home/idcs/Desktop/project/venv/bin/python3 -m pytest -q \
  -p no:cacheprovider tests/test_rs485_first_contact.py
```

Fixtures cover all forbidden function bytes, fake silent/corrupt/intermittent/
wrong-address input, actual private PTY bytes and silent deadlines, unsigned
status/signed feedback, owner scans, `flock`, `TIOCEXCL`, the open race, bounded
budgets, JSON/summary failures, and cleanup. They never start a device service.
