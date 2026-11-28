# RoomFit

**A personal shopping agent that knows your room.** Film your room on your phone and
RoomFit builds a 3D model of it. Then text it *"find me a desk under $200"*. It hunts this
week's Black Friday deals, checks every product against your room with a geometric fit
engine, and tells you straight:

- **Fits**: here's where it goes.
- **Fits if you move something**: "slide the bed 35 cm east and move the nightstand to
  the west wall", with a picture of the new layout.
- **Fits, but over budget**: "$24 (12%) over your $200 budget", spelled out.
- **Doesn't fit**: "I checked 8 desks on sale and none fit. The widest that would fit
  that wall is about 110 cm."

Built for [Fly.io Hacksgiving 2026](https://fly.io/hacksgiving/). It runs on a
**Fly.io Sprite** and reaches Claude through the **Anthropic** Sprites connector (plus the **Apify** connector as an optional deal source).

---

## How it works

```
 phone video ──► keyframes ──► Claude vision ──► room model (cm) ──► 3D viewer
   (web / Telegram)  (sharpest per segment)   (schema-constrained)    (three.js)
                                                   │
 "desk under $200" ──► agent (Claude tool loop) ───┤
                          │                        ▼
                          ├─► find_furniture ──► deal search ──► fit engine ──► layout PNGs
                          │     (web search + page fetch, or Apify)  (deterministic)
                          ├─► check_item_fit / update_room / show_layout
                          ▼
                 honest, grouped answer + layout pictures
```

| Piece | What it does |
|---|---|
| [scan/frames.py](roomfit/scan/frames.py) | Splits the video into equal segments and keeps the sharpest frame of each (Laplacian variance), so the whole walk-around is covered without motion blur. |
| [scan/reconstruct.py](roomfit/scan/reconstruct.py) | Claude vision turns the frames into a top-down plan: walls, doors, windows, every piece of furniture as a box, and which way each faces. Scale comes from standard-size anchors (doors, beds, outlets, ceiling height) plus any measurement you give. Output is constrained to a JSON schema and includes an honest ± uncertainty. |
| [fit.py](roomfit/fit.py) | **The LLM never decides whether something fits.** This does. It tries every wall position (5 cm steps) and free-standing spot, in both orientations. It keeps door swings clear, keeps tall things away from windows, and leaves room to open drawers. It checks on a 5 cm occupancy grid that a 60 cm walkway still connects the door to every piece of furniture. If nothing is free, it searches for moving one or two movable pieces. If that fails too, it explains why and works out the widest version that would fit. |
| [products/](roomfit/products/) | Deal search. **web** (default): Claude web search finds current deals, then opens each product page to read the exact assembled dimensions and price. Products without listed dimensions are set aside and never guessed. **apify**: an Apify actor discovers deal pages through the Sprites Apify connector, then Claude reads the pages. **demo**: a made-up offline catalog for testing. |
| [agent.py](roomfit/agent.py) | Claude tool-use loop with `find_furniture`, `check_item_fit`, `update_room` ("the wardrobe is built in", "the room is 3.2 m wide") and `show_layout`. Budget labels and fit verdicts come from code, and the agent reports them as-is. |
| [render.py](roomfit/render.py) | Floor-plan PNGs: the new item in orange, moved pieces as dashed ghosts with arrows to their new spots, and the moves written out underneath. |
| [web/](roomfit/web/) | Web UI: upload a video, explore the 3D model, chat with the agent, open any proposed layout in 3D. |
| [channels/telegram.py](roomfit/channels/telegram.py) | "Text my agent": send the bot a room video, then message it. Replies arrive as text plus layout pictures. |
| [sprite.py](roomfit/sprite.py) | Keeps the Sprite awake through the Sprite tasks API while a scan or deal hunt runs. |

### Why Sprites

The agent lives on a Sprite: a persistent Linux VM that sleeps when idle and wakes on the
next request. Rooms, chats and layouts are plain JSON and PNG files on its disk. Claude and
Apify calls go through **Sprites connectors**, so the app never holds an API key: the
gateway authenticates the Sprite and injects the credentials stored in your Fly.io org.

---

## Deploy to a Sprite

### 1. Install the Sprite CLI and log in

macOS/Linux: `curl -fsSL https://sprites.dev/install.sh | sh`

Windows (PowerShell):
```powershell
Invoke-WebRequest -Uri "https://sprites-binaries.t3.storage.dev/client/v0.0.1-rc48/sprite-windows-amd64.zip" -OutFile sprite.zip
Expand-Archive sprite.zip -DestinationPath $env:USERPROFILE\bin
[Environment]::SetEnvironmentVariable("Path", $env:Path + ";$env:USERPROFILE\bin", "User")
```
Then, in a new terminal: `sprite login`

### 2. Add the connectors (Fly.io dashboard → Sprites → Connectors)

- **Anthropic** (required): paste an Anthropic API key. Under access, allow the
  sprite named `roomfit`.
- **Apify** (optional): only needed for `ROOMFIT_PRODUCT_SOURCE=apify`.

RoomFit finds connected providers automatically via `https://api.sprites.dev/v1/gateway/list`.
To pin a connector, set `ANTHROPIC_GATEWAY_URL` / `APIFY_GATEWAY_URL` to the gateway URL
shown on the connector's page.

### 3. Configure

Create `.env.sprite` in the repo root (it's gitignored). See [.env.example](.env.example) for all options:

```ini
ROOMFIT_ACCESS_TOKEN=pick-a-long-random-string   # the URL will be public, so keep strangers out
ROOMFIT_PRODUCT_SOURCE=web
# Optional Telegram channel (step 5):
# TELEGRAM_BOT_TOKEN=123456:ABC...
# TELEGRAM_WEBHOOK_SECRET=long_random_letters_digits_underscores
# TELEGRAM_ALLOWED_CHAT_IDS=your_chat_id
# PUBLIC_BASE_URL=https://roomfit-xxxx.sprites.app
```

### 4. Deploy

```bash
./deploy/deploy.sh roomfit     # Git Bash on Windows works too
```

This creates the sprite, streams the committed code into it (private repos work), installs
dependencies, registers RoomFit as a Sprite service on port 8080, makes the URL public and
prints it. Open the URL, enter your access token, and scan a room (or start with the sample
room).

Logs: `sprite exec -- tail -f /.sprite/logs/services/roomfit.log`

### 5. Text your agent (Telegram, optional)

1. Message [@BotFather](https://t.me/BotFather) → `/newbot` → copy the token into `.env.sprite`.
2. Set `PUBLIC_BASE_URL` to the sprite URL, and pick a `TELEGRAM_WEBHOOK_SECRET`.
3. Redeploy, then register the webhook:
   ```bash
   ./deploy/deploy.sh roomfit
   sprite exec -- bash -c 'cd ~/roomfit && .venv/bin/python -m roomfit.channels.telegram set-webhook'
   ```
4. Send `/start` to your bot. It replies with your chat id. Put that id in
   `TELEGRAM_ALLOWED_CHAT_IDS` and redeploy, so only you can use it.

Then send the bot a 30-60 s video of your room (Telegram caps bot downloads at 20 MB), and
ask away: *"bookshelf under $80"*, *"will a 210 x 95 cm sofa fit?"*, *"the armchair is
gone now"*.

---

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-ant-...               # off a Sprite, use a key directly
uvicorn roomfit.web.app:app --reload --port 8080
pytest                                            # 38 tests, no network or API key needed
```

Set `ROOMFIT_PRODUCT_SOURCE=demo` to try the fit engine and UI against the bundled fake
catalog without spending on web search.

## Filming tips for a good scan

- Walk slowly around the room's edge, about 30-60 seconds, holding the phone at chest height.
- Show every wall and corner, the floor where it meets the walls, and every door and window.
- Start facing the wall you think of as the "main" wall. That wall becomes "north" in the model.
- Add one real measurement if you know it ("the window wall is 3.4 m"). It anchors the scale.

## Limitations (stated honestly)

- The 3D model is a **box model** (each piece of furniture is a box), not a photo-realistic
  mesh. That is enough for "will it fit", but measurements from a phone video carry roughly
  ±10-30 cm error. RoomFit says so, and flags tight fits with "measure before buying".
- Everything is treated as axis-aligned (parallel to the walls). Angled furniture and
  L-shaped rooms are approximated by their bounding boxes.
- Product dimensions come from retailer listings. Products whose pages don't list dimensions
  are reported as "couldn't verify", never as fitting.
- Prices and deals change fast; the agent reports what it saw at search time.
