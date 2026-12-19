# SSTV Discord Bridge (HackRF)

A Discord bot that bridges two text channels to a HackRF one, transmitting and
receiving SSTV (slow-scan television) images over the air:

- **`SSTV TX`** — anyone posts an image; the bot converts it to SSTV
  (Scottie 2 by default) and the HackRF transmits it, but only when the
  receiver is not already receiving something.
- **`SSTV RX`** — while not transmitting, the HackRF listens; decoded SSTV
  images are posted back to this channel.

The HackRF is half-duplex, so a single radio worker thread owns the device and
runs a `LISTENING / RECEIVING / TRANSMITTING` state machine that arbitrates
between the two channels.

> **Radio legality:** transmitting requires an amateur radio license valid in
> your jurisdiction. Only transmit on frequencies your license and the local
> band plan allow (e.g. 144.500 MHz NFM on 2 m, or 14.230 MHz USB on 20 m —
> check your region's plan). The HackRF produces harmonics and spurious
> emissions: always use a suitable band-pass/low-pass filter, keep the TX gain
> as low as practical, and test into a dummy load first.

## How it works

```
Discord #SSTV TX ──image──▶ bot ──▶ TX queue ──▶ radio worker ──▶ hackrf_transfer -t -
                                                  (state machine)
Discord #SSTV RX ◀─PNG── bot ◀── rx_image event ◀── sstv.decode ◀── demod ◀── hackrf_transfer -r -
```

- **TX path:** image attachment → resized to the mode resolution → SSTV audio
  (`sstv` package, Scottie 2 = 320x256, ~73 s) → NFM/USB/LSB modulator
  (numpy/scipy) → raw int8 IQ streamed to `hackrf_transfer -t -`.
- **RX path:** `hackrf_transfer -r -` raw int8 IQ → streaming decimation to the
  audio rate → FM discriminator or FFT sideband selection → band-pass to the
  SSTV tone range → squelch gate (RMS in the 1000-2500 Hz SSTV band, with
  attack/hang debounce and a pre-buffer so the VIS header is never clipped) →
  `sstv.decode()` with **automatic mode detection from the VIS header** (all 18
  supported modes: Scottie 1/2/DX, Martin 1/2, Robot 36/72, Wraase, Pasokon,
  PD 50-290). If auto-detection finds no header, each mode is retried forced
  (fallback images are labeled "mode guessed" in Discord). `SSTV_MODE` only
  chooses what you **transmit**; `RX_MODE` can force a single receive mode.
- **Mutual exclusion & queueing:** images posted in the TX channel are always
  **queued** (🕒 clock reaction, switching to ⏳ while transmitting) and
  transmitted in FIFO order once the receiver
  is free — while `RECEIVING` (squelch open or decoding) queued images wait;
  while `TRANSMITTING` no reception happens, so received images can only be
  posted when not transmitting. The queue is capped by `TX_QUEUE_MAX`
  (default 10); when full, new posts get ❌.

Discord reactions on TX messages: 🕒 queued/waiting, ⏳ transmitting,
✅ done, ❌ queue full, ⚠️ failed.

## Requirements

- HackRF One (or compatible) + the HackRF tools providing `hackrf_transfer`
  (e.g. `sudo apt install hackrf` on Debian/Ubuntu)
- Python 3.10+
- A Discord bot token
- Antenna(s) suitable for your chosen band, plus filtering (see warning above)

## Discord setup

1. Create an application + bot in the
   [Discord Developer Portal](https://discord.com/developers/applications) and
   copy the bot token.
2. Invite the bot to your server with these permissions: **View Channels**,
   **Send Messages**, **Attach Files**, **Add Reactions**, **Read Message
   History**.
3. In the Developer Portal, open **Bot → Privileged Gateway Intents** and
   enable **Message Content Intent**, then save. This is required: Discord
   gates the `attachments` field of gateway messages behind this intent, so
   without it image uploads arrive at the bot with **zero attachments** (the
   message itself still arrives). For a bot in a small server no review is
   needed — just toggle it on. The code also requests the intent
   (`intents.message_content = True`); both sides must be enabled.
3. Create two text channels. Discord forces lowercase hyphenated names, so name
   them **`sstv-tx`** and **`sstv-rx`** (the bot matches names
   case-insensitively and treats spaces/underscores as hyphens), or set
   `TX_CHANNEL_ID` / `RX_CHANNEL_ID` in `.env` to the exact channel IDs
   (recommended).

## Installation

```sh
git clone https://github.com/fred-corp/sstv-discord-bridge.git
cd sstv-discord-bridge
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
$EDITOR .env   # set DISCORD_TOKEN and your frequency/modulation
```

## Configuration

All settings are environment variables (loaded from `.env`). See
`.env.example` for the full annotated list. The important ones:

| Variable | Default | Meaning |
|---|---|---|
| `DISCORD_TOKEN` | — | Bot token (required) |
| `TX_CHANNEL_ID` / `RX_CHANNEL_ID` | — | Channel IDs (overrides name matching) |
| `TX_CHANNEL_NAME` / `RX_CHANNEL_NAME` | `SSTV TX` / `SSTV RX` | Channel names to match |
| `HACKRF_FREQUENCY_HZ` | `144500000` | Center frequency in Hz |
| `MODULATION` | `nfm` | `nfm`, `usb` or `lsb` |
| `HACKRF_SAMPLE_RATE` | `2822400` | IQ rate, 2-20 MHz, multiple of `AUDIO_SAMPLE_RATE` |
| `AUDIO_SAMPLE_RATE` | `44100` | SSTV audio rate |
| `HACKRF_TX_GAIN_DB` | `20` | TX VGA gain 0-47 dB (start low!) |
| `HACKRF_RX_LNA_DB` / `HACKRF_RX_VGA_DB` | `16` / `20` | RX gains |
| `FM_DEVIATION_HZ` | `5000` | NFM deviation used for modulation/demod normalization |
| `SSTV_MODE` | `SCOTTIE_2` | Mode used when **transmitting** (RX auto-detects) |
| `RX_MODE` | `auto` | `auto` = VIS auto-detect + fallback through all 18 modes; or force one mode |
| `SAVE_CAPTURES` / `CAPTURE_DIR` | `false` / `captures` | Save every received transmission as WAV for diagnostics |
| `TX_QUEUE_MAX` | `10` | Max images waiting for transmission; beyond that, new posts get ❌ |
| `SQUELCH_THRESHOLD` | `0.05` | RMS threshold in the 1000-2500 Hz band that opens the squelch |
| `MIN_CAPTURE_S` / `MAX_CAPTURE_S` | `3` / `150` | Capture length bounds before decoding |

## Running

```sh
python main.py                 # start the bridge
python main.py --log-level DEBUG
python main.py --self-test     # hardware-free loopback test, no radio/Discord needed
```

`--self-test` runs the full chain (image → SSTV → modulate → int8 IQ → demod →
decode) for NFM, USB and LSB at your configured sample rates and prints the
decoded image error plus the observed squelch RMS range — handy for picking
`SQUELCH_THRESHOLD` before going on air.

## Tuning the squelch

The squelch opens when the RMS of the demodulated audio in the 1000-2500 Hz
SSTV band exceeds `SQUELCH_THRESHOLD`. Run with `--log-level DEBUG` to see the
per-chunk RMS values, then set the threshold between the noise floor and the
signal level (the self-test prints both). If the threshold is too low you will
get false captures (logged as "no SSTV image found in capture"); too high and
real transmissions are missed and TX requests are never blocked.

## Troubleshooting

Run with `python main.py --log-level DEBUG` and post a test image. The log
tells you exactly where the request stops:

- `message in #<name> (id=...) from <user>: N attachment(s)` — the bot saw your
  message. If this line never appears, the bot cannot see the channel/message
  (permissions, wrong server, or you posted inside a thread). If the id differs
  from your channel, set `TX_CHANNEL_ID` explicitly.
- `... (not the TX channel)` — the bot resolved a different channel than the
  one you posted in; set `TX_CHANNEL_ID`/`RX_CHANNEL_ID`.
- `TX channel message ... but no images` — the attachment was not recognized as
  an image (upload the file directly, not a link).
- `message in #sstv-tx ... 0 attachment(s)` even though you uploaded an image —
  the **Message Content intent** is not enabled (Developer Portal → Bot →
  Privileged Gateway Intents, plus `intents.message_content = True` in code;
  see *Discord setup*). `0 attachment(s), 1 embed(s)` instead means you pasted
  an image link rather than uploading the file.
- `TX request queued: ...` then `TX request waiting for receiver to become
  free: ...` — the image is queued (🕒) and will transmit once the squelch
  closes; if it waits forever, the squelch may be stuck open (see *Tuning the
  squelch*). `TX started: ...` means transmission began. A ❌ reaction means
  the queue is full (`TX_QUEUE_MAX`).
- `Ignoring exception in on_message` — a Discord API/permissions error.
- **Image decoded (`decoded image: ...` in the log) but nothing posted to
  `#sstv-rx`** — the bot may lack permissions *in that channel*: it needs
  **View Channel**, **Send Messages**, **Attach Files** (required to upload the
  PNG) and **Read Message History**. Check channel-specific overrides too. The
  log now shows `posting received image to #...` and any send error explicitly.

Other common issues:
- **`hackrf_transfer not found`** — install the HackRF tools; verify with
  `hackrf_info`.
- **RX error / `hackrf_transfer RX stopped`** — usually no antenna, wrong
  gains, or another program holding the device. The worker retries automatically.
- **Channel not found** — Discord channel names are lowercase with hyphens;
  use `TX_CHANNEL_ID`/`RX_CHANNEL_ID` to be exact.
- **TX failed** — the bot replies with the `hackrf_transfer` error output.
- **Decoded images look wrong** — check `MODULATION` matches what stations
  around you use (NFM on VHF/UHF, USB/LSB on HF) and that `HACKRF_FREQUENCY_HZ`
  is the dial frequency (for SSB, the suppressed-carrier frequency; SSB is
  sensitive to frequency offset, NFM is not).
- **`no SSTV image found in capture`** — a signal was received but not decoded.
  The log now prints the capture peak/RMS and the **strongest tones** in it:
  SSTV uses 1200/1500/1900/2300 Hz, so if the peaks sit elsewhere, the
  modulation or frequency does not match the sender. Also watch for
  `IQ clipping` warnings (lower `HACKRF_RX_LNA_DB`/`HACKRF_RX_VGA_DB`). Set
  `SAVE_CAPTURES=true` to write every capture to `CAPTURE_DIR` as a WAV you can
  inspect (e.g. with QSSTV) or share for debugging. The decoder also retries
  every mode forced when the VIS header is missed — check for
  `decoded with forced mode` in the log.

## Project layout

```
main.py                 entry point (--self-test, --log-level)
sstv_bridge/
  config.py             env-based configuration + validation
  dsp.py                int8 IQ conversion, streaming resampler, NFM/SSB mod/demod, squelch
  radio.py              HackRF driver (hackrf_transfer subprocess, RX/TX streaming)
  codec.py              SSTV encode/decode wrappers (sstv package)
  worker.py             radio worker thread + LISTENING/RECEIVING/TRANSMITTING state machine
  bot.py                discord.py bot (TX channel watcher, RX poster, reactions)
  selftest.py           hardware-free loopback used by --self-test and the tests
tests/                  pytest suite (DSP, codec, full loopback, worker state machine)
```

## Testing

```sh
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

The suite includes a full simulated over-the-air loopback for every modulation
(image → Scottie 2 → modulate → int8 IQ → demod → decode → compare) and worker
state-machine tests against a fake radio — no HackRF required.
