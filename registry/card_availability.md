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
| 2026-12-06 | 10:41 | L4 | T4 | about 7 | The trial's part 1. Seen by the owner; asked again |
| 2026-12-06 | about 10:48 | L4 | T4 | about 6 | Asked by the owner. "The selected GPU type was not available. You are now connected to a T4." Deleted at once |
| 2026-12-06 | 10:55 | L4 | T4 | about 7.5 | Deleted at once |
| 2026-12-06 | 11:07 | L4 | T4 | about 7 | Deleted at once |
| 2026-12-06 | 11:22 | L4 | not seen | — | The AI session lost sight of it. At 12:05 a CPU-only runtime was connected, since 12:05; deleted |
| 2026-12-06 | 12:06 | L4 | T4 | about 7.5 | Deleted at once |
| 2026-12-06 | 12:18 | A100 | T4 | about 13 | Asked for by the owner's idea, that a higher card falls back to an L4. It fell back to a T4. Deleted at once |
| 2026-12-06 | 12:33 | L4 | T4 | about 9.5 | The last try. Then the owner stopped, at a busy hour. Ended with *Disconnect and delete runtime*: the trash in *Manage sessions* gave the "tunnelEndpoint" error again |
| 2026-12-13 | 11:47 | L4 | T4 | about 3 | In the app's browser pane. The page was reloaded while the request was allocating, and a freshly loaded notebook asks for a T4, so whether this was Colab's fallback is not known. No notice was seen. Deleted at about 11:52 |
| 2026-12-13 | 11:54 | L4 | not seen | — | In the app's browser pane, which was closed while the request was allocating. *Manage sessions* showed no session at about 12:00 and at 12:10 |
| 2026-12-13 | 12:02 | L4 | T4 | 5 to 7 | In the owner's Chrome. "The selected GPU type is not available. You are now connected to a T4 GPU", shown in Turkish. Colab rewrote the runtime type to T4. Deleted at 12:10 with *Disconnect and delete runtime* |
| 2026-12-13 | 13:59 | L4 | T4 | under 8 | In the owner's Chrome, from the same tab as the 12:02 request, with the type set to L4 again. The same notice. Deleted at 14:08; *Manage sessions* then showed none |
| 2026-12-13 | 14:14 | L4 | nothing | under 20, then the tool gave up | The first request through Google's Colab CLI (`colab new --gpu L4`, version 0.8.1, on Windows, which the tool does not support). "Allocation request for L4 timed out." No card came, so nothing was charged and nothing had to be deleted: `colab sessions` showed none and the balance stayed at 82.10 |
| 2026-12-13 | 19:13 | L4 | L4 | about 7 | Through the Colab CLI again, the first of up to six requests the owner allowed. "Session READY", hardware L4, 2.73 units an hour by `colab usage`. Nothing was run on it. The AI session opened the CLI's attach link through its browser tool, which altered the link, and the notebook started a CPU runtime of its own; whether the unaltered link attaches is not known. The owner chose to stop. Stopped at about 19:28 with `colab stop`; the balance went from 82.10 to 81.68 |
| 2026-12-13 | about 21:28 | L4 | L4 | not timed | In the owner's Chrome, from the turn notebook, connected by the owner. 22.5 GB, 2.73 units an hour. The first session of the rehearsal of G1 ran on it. Deleted by the owner at about 22:41 |
