# Which cards Colab connects

One line for each request for a card other than a T4, on the paying account.
The card for G3 is chosen after G1 and G2, and this table is what that choice
has to go on. See [docs/RELAY_TURN.md](../docs/RELAY_TURN.md), "Which cards
connect".

The account has a Pay As You Go balance and no subscription. Times are UTC.
Every line is what was seen once.

| Date | Hour (UTC) | Asked for | What came | Minutes | Note |
| --- | --- | --- | --- | --- | --- |
| 2026-12-05 | 16:55 | L4 | L4 | about 2.5 | The first paid session |
| 2026-12-05 | 17:35 | A100 | nothing | 8, then given up | An L4 session was still alive for part of the wait |
| 2026-12-05 | 17:45 | A100 | L4 | about 5 | No notice was seen |
| 2026-12-05 | about 18:05 | A100 | L4 | not timed | By the *Reconnect* button |
| 2026-12-05 | 18:59 | A100 | L4 | about 8 | "The selected GPU type was not available. You are now connected to a L4." |
| 2026-12-05 | 19:07 | G4 | G4 | about 7 | 95.6 GB, about 12.35 units an hour |
| 2026-12-05 | 21:04 | G4 | nothing | 8, then given up | The one try of the rehearsal's session. The request was left pending |
| 2026-12-05 | about 21:12, not written down | L4, by changing the type while the G4 request was pending | A100 | under 3; the runtime's own uptime puts its start at 21:13 | "The selected GPU type was not available. You are now connected to a A100." 40.0 GB, about 9.59 units an hour. G0's reduced probe ran on it |
| 2026-12-05 | 21:40 | L4 | L4 | about 1.5 | From a freshly loaded notebook, no session active. The rehearsal |
