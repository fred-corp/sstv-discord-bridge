"""Discord bot side of the bridge.

Watches the TX channel for image attachments and queues them on the radio
worker; posts decoded SSTV images to the RX channel. Worker events are
marshalled from the worker thread onto the asyncio loop.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os

import discord
from PIL import Image

from .config import Config
from .worker import RadioWorker

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


def normalize_channel_name(name: str) -> str:
    return name.strip().lower().replace(" ", "-").replace("_", "-")


def is_image_attachment(att: discord.Attachment) -> bool:
    content_type = (att.content_type or "").lower()
    if content_type.startswith("image/"):
        return True
    return os.path.splitext(att.filename)[1].lower() in IMAGE_EXTENSIONS


def resolve_channels(client: discord.Client, cfg: Config):
    """Return (tx_channel, rx_channel); raise RuntimeError with guidance if missing."""

    def find(channel_id, name):
        if channel_id:
            ch = client.get_channel(channel_id)
            if ch is None:
                raise RuntimeError(
                    f"channel ID {channel_id} not found - is the bot a member of the server?"
                )
            return ch
        want = normalize_channel_name(name)
        for guild in client.guilds:
            if cfg.guild_id is not None and guild.id != cfg.guild_id:
                continue
            for ch in guild.text_channels:
                if normalize_channel_name(ch.name) == want:
                    return ch
        raise RuntimeError(
            f"text channel {name!r} not found - create it (Discord names are lowercase, "
            f"e.g. '#{want}') or set the channel ID environment variable"
        )

    return find(cfg.tx_channel_id, cfg.tx_channel_name), find(
        cfg.rx_channel_id, cfg.rx_channel_name
    )


class BridgeBot(discord.Client):
    def __init__(self, cfg: Config, worker: RadioWorker):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.cfg = cfg
        self.worker = worker
        self.tx_channel = None
        self.rx_channel = None
        worker.on_event = self._on_worker_event

    async def on_ready(self):
        try:
            self.tx_channel, self.rx_channel = resolve_channels(self, self.cfg)
        except RuntimeError as exc:
            log.error("%s", exc)
            await self.close()
            return
        log.info(
            "watching #%s (id=%d) (TX requests) and #%s (id=%d) (received images)",
            self.tx_channel.name,
            self.tx_channel.id,
            self.rx_channel.name,
            self.rx_channel.id,
        )
        log.debug(
            "visible text channels: %s",
            [(g.name, c.name, c.id) for g in self.guilds for c in g.text_channels],
        )
        log.info("bridge ready, logged in as %s", self.user)

    async def on_message(self, message: discord.Message):
        if message.author.bot:
            return
        in_tx_channel = self.tx_channel is not None and message.channel.id == self.tx_channel.id
        if message.attachments or in_tx_channel:
            log.debug(
                "message in #%s (id=%s) from %s: %d attachment(s), %d embed(s)%s",
                getattr(message.channel, "name", message.channel.id),
                message.channel.id,
                message.author,
                len(message.attachments),
                len(message.embeds),
                "" if in_tx_channel else " (not the TX channel)",
            )
        if not in_tx_channel:
            return
        attachments = [a for a in message.attachments if is_image_attachment(a)]
        if message.attachments and not attachments:
            log.info(
                "TX channel message from %s had %d attachment(s) but no images: %s",
                message.author,
                len(message.attachments),
                [a.filename for a in message.attachments],
            )
        for att in attachments:
            await self._handle_tx_attachment(message, att)

    async def _react(self, message: discord.Message, emoji: str):
        try:
            await message.add_reaction(emoji)
        except Exception as exc:
            log.warning("could not add %s reaction: %s", emoji, exc)

    async def _reply(self, message: discord.Message, text: str):
        try:
            await message.reply(text, mention_author=False)
        except Exception as exc:
            log.warning("could not reply: %s", exc)

    async def _handle_tx_attachment(self, message: discord.Message, att: discord.Attachment):
        log.info(
            "TX request from %s: %s (%s, %d bytes)",
            message.author,
            att.filename,
            att.content_type,
            att.size,
        )
        try:
            data = await att.read()
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception as exc:
            log.warning("could not read attachment %s: %s", att.filename, exc)
            await self._react(message, "\u26a0\ufe0f")
            return
        label = f"{message.author.display_name}: {att.filename}"
        meta = {"channel_id": message.channel.id, "message_id": message.id}
        accepted = self.worker.request_tx(img, label=label, meta=meta)
        log.info(
            "TX request %s: %s",
            label,
            "queued" if accepted else f"rejected (radio state={self.worker.state.value})",
        )
        if not accepted:
            await self._react(message, "\u274c")
            await self._reply(message, "receiver is busy receiving - try again in a moment.")
            return
        await self._react(message, "\u23f3")

    def _on_worker_event(self, event: dict):
        loop = getattr(self, "loop", None)
        if loop is None or not loop.is_running():
            log.warning(
                "dropping worker event %s: event loop not running", event.get("type")
            )
            return
        future = asyncio.run_coroutine_threadsafe(self._handle_event(event), loop)

        def _log_failure(fut):
            try:
                fut.result()
            except Exception:
                log.exception("handling worker event %s failed", event.get("type"))

        future.add_done_callback(_log_failure)

    async def _handle_event(self, event: dict):
        etype = event.get("type")
        if etype == "rx_image":
            await self._post_rx_image(event)
        elif etype == "tx_result":
            await self._handle_tx_result(event)

    async def _post_rx_image(self, event: dict):
        if self.rx_channel is None:
            log.error("cannot post received image: RX channel not resolved")
            return
        labels = [event.get("mode", "unknown")]
        if not event.get("complete", True):
            labels.append("partial")
        if event.get("guessed", False):
            labels.append("mode guessed, VIS header not detected")
        content = f"\U0001f4e5 SSTV image received ({', '.join(labels)})"
        log.info("posting received image to #%s (%s)", self.rx_channel.name, ", ".join(labels))
        try:
            await self.rx_channel.send(
                content=content,
                file=discord.File(io.BytesIO(event["png"]), filename="sstv-rx.png"),
            )
        except Exception as exc:
            log.error(
                "could not post received image to #%s: %s", self.rx_channel.name, exc
            )

    async def _handle_tx_result(self, event: dict):
        meta = event.get("meta") or {}
        channel_id = meta.get("channel_id")
        if not channel_id:
            return
        ch = self.get_channel(channel_id)
        if ch is None:
            return
        try:
            msg = await ch.fetch_message(meta["message_id"])
        except Exception:
            return
        try:
            await msg.remove_reaction("\u23f3", self.user)
        except Exception:
            pass
        status = event.get("status")
        if status == "ok":
            await self._react(msg, "\u2705")
        elif status == "busy":
            await self._react(msg, "\u274c")
            await self._reply(msg, "skipped: the receiver became busy before transmission.")
        else:
            await self._react(msg, "\u26a0\ufe0f")
            error = (event.get("error") or "unknown error")[:1500]
            await self._reply(msg, f"transmission failed: {error}")
