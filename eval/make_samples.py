"""Creates the sample files. They are committed, so you only need this to change them.

Scripted files give exact answers and times to score against. The NASA files are public domain
and check that the system also copes with real photos, speech and footage.
Run from backend/:  uv run python ../eval/make_samples.py
"""

import asyncio
import io
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import httpx
import numpy as np
from openai import AsyncOpenAI
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "samples"
RATE = 24_000
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

MEETING = [
    ("priya", "alloy", "Good morning everyone. Let's start with the launch date for the Heron app."),
    ("marco", "onyx", "We planned for March second, but the payment tests are still failing on older Android phones."),
    ("priya", "alloy", "How long do you need to fix that?"),
    ("marco", "onyx", "One more week. So I propose we move the launch to March ninth."),
    ("priya", "alloy", "Agreed. The launch is now March ninth. Marco, you own the payment fix."),
    ("lena", "shimmer", "On marketing, the budget is forty two thousand euros. I would spend most of it on podcasts, not on billboards."),
    ("priya", "alloy", "Why not billboards?"),
    ("lena", "shimmer", "Last year the billboards cost us nineteen thousand and brought in almost no sign ups."),
    ("priya", "alloy", "Fine, podcasts it is. Last topic, support. We will hire two more people before the launch."),
    ("marco", "onyx", "One risk to mention. Our hosting contract ends on March thirty first, and nobody has renewed it yet."),
    ("priya", "alloy", "I will call the hosting provider on Thursday. Thanks everyone."),
]

DEMO = [
    ("Welcome to this short tour of Heron, the app that helps small shops track their stock.", "title"),
    ("This is the dashboard. It shows what sold today and which items are running low.", "dashboard"),
    ("To add a product, press the plus button and scan the barcode with your camera.", "scan"),
    ("Heron can also warn you by email before an item runs out.", "alerts"),
    ("Here are our plans. Pick the one that suits the size of your shop.", "pricing"),
    ("Thank you for watching. You can try Heron free for fourteen days.", "end"),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(BOLD if bold else FONT, size)


def slide(name: str) -> Image.Image:
    im = Image.new("RGB", (1280, 720), "#f6f4ee")
    d = ImageDraw.Draw(im)
    ink, teal, red = "#1f2a2e", "#14746f", "#c8452d"
    d.rectangle([0, 0, 1280, 84], fill=teal)
    d.text((40, 20), "HERON", font=font(40, True), fill="white")
    if name == "title":
        d.ellipse([500, 190, 780, 470], fill=teal)
        d.text((585, 255), "H", font=font(130, True), fill="white")
        d.text((420, 530), "Stock tracking for small shops", font=font(32), fill=ink)
    elif name == "dashboard":
        d.text((60, 120), "Today's sales", font=font(34, True), fill=ink)
        d.text((60, 170), "$1,284", font=font(80, True), fill=teal)
        d.text((60, 320), "Running low", font=font(34, True), fill=ink)
        for i, (item, left) in enumerate([("Oat milk", 3), ("Rye bread", 5), ("Green tea", 2)]):
            y = 380 + i * 80
            d.rounded_rectangle([60, y, 620, y + 62], 12, fill="white", outline="#d8d3c5", width=2)
            d.text((84, y + 14), item, font=font(28), fill=ink)
            d.text((480, y + 14), f"{left} left", font=font(28, True), fill=red)
        for i, h in enumerate([120, 180, 150, 260, 310, 220, 380]):
            d.rectangle([720 + i * 70, 640 - h, 766 + i * 70, 640], fill=teal)
            d.text((728 + i * 70, 650), "MTWTFSS"[i], font=font(26), fill=ink)
    elif name == "scan":
        d.rounded_rectangle([470, 120, 810, 690], 40, fill=ink)
        d.rectangle([495, 170, 785, 630], fill="white")
        for i, w in enumerate([6, 3, 9, 4, 4, 8, 3, 6, 10, 3, 5, 7]):
            d.rectangle([535 + i * 18, 280, 535 + i * 18 + w, 430], fill=ink)
        d.text((552, 445), "5 901234 123457", font=font(24), fill=ink)
        d.ellipse([900, 330, 1020, 450], fill=teal)
        d.text((934, 345), "+", font=font(80, True), fill="white")
    elif name == "alerts":
        d.rounded_rectangle([290, 200, 990, 520], 20, fill="white", outline="#d8d3c5", width=3)
        d.text((330, 235), "From: alerts@heron.example", font=font(26), fill="#6b7276")
        d.text((330, 290), "Green tea will run out on Friday", font=font(36, True), fill=ink)
        d.text((330, 360), "Suggested order: 24 boxes", font=font(30), fill=ink)
    elif name == "pricing":
        for i, (plan, price, note) in enumerate([("Solo", "$9", "1 shop"), ("Team", "$29", "up to 5 shops"), ("Chain", "$89", "unlimited shops")]):
            x = 90 + i * 380
            d.rounded_rectangle([x, 160, x + 340, 600], 20, fill="white", outline=teal if i == 1 else "#d8d3c5", width=6 if i == 1 else 3)
            d.text((x + 36, 200), plan, font=font(38, True), fill=ink)
            d.text((x + 36, 280), price, font=font(90, True), fill=teal)
            d.text((x + 36, 400), "per month", font=font(26), fill="#6b7276")
            d.text((x + 36, 480), note, font=font(30), fill=ink)
    else:
        d.text((330, 300), "Try it free for 14 days", font=font(56, True), fill=ink)
        d.text((480, 390), "heron.example", font=font(40), fill=teal)
    return im


def receipt() -> Image.Image:
    im = Image.new("RGB", (900, 1250), "#b9ab98")
    d = ImageDraw.Draw(im)
    d.rectangle([130, 60, 770, 1190], fill="#fdfcf8")
    d.text((250, 110), "CAFE LINDEN", font=font(50, True), fill="#222")
    d.text((300, 180), "14 February 2026  18:42", font=font(24), fill="#555")
    rows = [("2 x Flat white", "9.00"), ("1 x Mushroom risotto", "17.50"), ("1 x Lentil soup", "8.50"), ("1 x Apple tart", "6.50"), ("1 x Sparkling water", "3.50")]
    for i, (a, b) in enumerate(rows):
        d.text((175, 290 + i * 70), a, font=font(32), fill="#222")
        d.text((640, 290 + i * 70), b, font=font(32), fill="#222")
    for i, (a, b) in enumerate([("Subtotal", "45.00"), ("Tip", "5.00"), ("TOTAL EUR", "50.00")]):
        d.text((175, 720 + i * 70), a, font=font(36, i == 2), fill="#222")
        d.text((630, 720 + i * 70), b, font=font(36, i == 2), fill="#222")
    d.text((175, 980), "Paid by card  **** 8821", font=font(28), fill="#555")
    d.text((175, 1030), "Table 7   Served by Noor", font=font(28), fill="#555")
    return im


async def speak(client: AsyncOpenAI, voice: str, text: str) -> np.ndarray:
    r = await client.audio.speech.create(model="gpt-4o-mini-tts", voice=voice, input=text, response_format="pcm")
    pcm = np.frombuffer(r.content, dtype=np.int16)
    loud = np.flatnonzero(np.abs(pcm) > 400)  # trim, so that the recorded times are exact
    return pcm[loud[0] : loud[-1]]


def join(parts: list[np.ndarray], gap: float) -> tuple[np.ndarray, list[tuple[float, float]]]:
    out, times, at = [], [], 0.0
    for p in parts:
        times.append((round(at, 2), round(at + len(p) / RATE, 2)))
        out += [p, np.zeros(int(gap * RATE), dtype=np.int16)]
        at += len(p) / RATE + gap
    return np.concatenate(out), times


def wav(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


async def main() -> None:
    OUT.mkdir(exist_ok=True)
    client = AsyncOpenAI()
    receipt().save(OUT / "receipt.png")
    meeting, demo = await asyncio.gather(
        asyncio.gather(*(speak(client, v, t) for _, v, t in MEETING)),
        asyncio.gather(*(speak(client, "nova", t) for t, _ in DEMO)),
    )
    truth = {}
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        pcm, times = join(meeting, 0.6)
        wav(t / "m.wav", pcm)
        ffmpeg("-i", str(t / "m.wav"), "-b:a", "64k", str(OUT / "team-meeting.mp3"))
        truth["team-meeting.mp3"] = [{"start": a, "end": b, "who": w, "text": s} for (a, b), (w, _, s) in zip(times, MEETING)]

        pcm, times = join(demo, 2.5)
        wav(t / "d.wav", pcm)
        lines = []
        for i, (_, name) in enumerate(DEMO):
            slide(name).save(t / f"{name}.png")
            end = times[i + 1][0] if i + 1 < len(times) else len(pcm) / RATE
            lines.append(f"file '{t / name}.png'\nduration {end - times[i][0]:.3f}")
        (t / "list.txt").write_text("\n".join(lines) + f"\nfile '{t / DEMO[-1][1]}.png'\n")
        # A red dot flashes on the pricing slide for 0.8 seconds and is never mentioned in the narration.
        flash = times[4][0] + 2
        ffmpeg(
            "-f", "concat", "-safe", "0", "-i", str(t / "list.txt"), "-i", str(t / "d.wav"),
            "-vf", f"fps=25,drawbox=x=1140:y=100:w=90:h=40:color=red:t=fill:enable='between(t,{flash},{flash + 0.8})',format=yuv420p",
            "-c:v", "libx264", "-crf", "26", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart",
            str(OUT / "product-demo.mp4"),
        )  # fmt: skip
        truth["product-demo.mp4"] = [{"start": a, "end": b, "slide": n, "text": s} for (a, b), (s, n) in zip(times, DEMO)]
    (OUT / "truth.json").write_text(json.dumps(truth, indent=1))

    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as http:
        async def asset(nasa_id: str) -> list[str]:
            r = await http.get(f"https://images-api.nasa.gov/asset/{nasa_id}")
            r.raise_for_status()
            return [i["href"].replace("http://", "https://").replace(" ", "%20") for i in r.json()["collection"]["items"]]

        for nasa_id, name in [("as11-40-5875", "moon-flag.jpg"), ("as08-14-2383", "earthrise.jpg")]:
            links = await asset(nasa_id)
            url = next((x for k in ("~large", "~medium", "~orig") for x in links if k in x and x.endswith(".jpg")), None)
            im = Image.open(io.BytesIO((await http.get(url)).content)).convert("RGB")
            im.thumbnail((1600, 1600))
            im.save(OUT / name, quality=85)
        links = await asset("Earthrise - A Conversation with Apollo 8 Astronaut Bill Anders (Official NASA Video)")
        video = next(x for k in ("~small.mp4", "~mobile.mp4", "~medium.mp4", "~orig.mp4") for x in links if x.endswith(k))
        ffmpeg("-ss", "20", "-t", "100", "-i", video, "-vf", "scale=-2:480", "-c:v", "libx264", "-crf", "28",
               "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(OUT / "anders-interview.mp4"))  # fmt: skip
    for f in sorted(OUT.iterdir()):
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")


asyncio.run(main())
