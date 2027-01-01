# RoomFit

**Watch the demo:** the hosted version is offline for now, so the video below shows RoomFit in action.

[![RoomFit demo video: click to watch on YouTube](https://img.youtube.com/vi/Nlaza4xDwGM/maxresdefault.jpg)](https://youtu.be/Nlaza4xDwGM)

*Click the image to watch the demo on YouTube.*

**A personal shopping agent that knows your room.** Film your room on your phone and upload
it, and RoomFit builds a 3D model of it. Then ask it *"find me a desk under $200"*. It hunts this
week's Black Friday deals, checks every product against your room with a geometric fit
engine, and tells you straight:

- **Fits**: here's where it goes.
- **Fits if you move something**: "slide the bed 35 cm east and move the nightstand to
  the west wall", with a picture of the new layout.
- **Fits, but over budget**: "$24 (12%) over your $200 budget", spelled out.
- **Doesn't fit**: "I checked 8 desks on sale and none fit. The widest that would fit
  that wall is about 110 cm."

Every deal that fits drops into the 3D model of your room. For a room you scanned, **See it in
my room** paints the product into a real frame of your own video, at its real size, from the
widest view of that spot, with more angles on request.

Built for [Fly.io Hacksgiving 2026](https://fly.io/hacksgiving/). It runs on a
**Fly.io Sprite** and reaches Claude through the **Anthropic** Sprites connector (plus the **Apify** connector as an optional deal source).
The room pictures use an image-editing model through OpenRouter (optional).

---

## How it works

```
 phone video ──► keyframes ──► Claude vision ──► room model (cm) ──► 3D viewer
   (web upload)      (sharpest per segment)   (schema-constrained)    (three.js)
                                                   │
 "desk under $200" ──► agent (Claude tool loop) ───┤
                          │                        ▼
                          ├─► find_furniture ──► deal search ──► fit engine ──► layout PNGs
                          │     (web search + page fetch, or Apify)  (deterministic)
                          ├─► check_item_fit / update_room / show_layout
                          ▼
                 honest, grouped answer + layout pictures
                          │
 "See it in my room" ─────┴─► Claude picks the frames that show the spot ──► image model paints it in
```

| Piece | What it does |
|---|---|
| [scan/frames.py](roomfit/scan/frames.py) | Picks 12-36 frames depending on the video's length: sharp, full of structure, and different from each other, so the whole walk-around is covered without blur or near-duplicates. |
| [scan/reconstruct.py](roomfit/scan/reconstruct.py) | Claude vision turns the frames into a top-down plan: walls, doors, windows, every piece of furniture as a box, and which way each faces. It logs what each frame sees, orients the room from the entrance and your "what's where as you walk in" note, then checks its own draft against a rendered plan. Scale comes from standard-size anchors (doors, beds, outlets, ceiling height) plus any measurement you give. Output is constrained to a JSON schema and includes an honest ± uncertainty. |
| [fit.py](roomfit/fit.py) | **The LLM never decides whether something fits.** This does. It tries every wall position (5 cm steps) and free-standing spot, in both orientations. It keeps door swings clear, keeps tall things away from windows, and leaves room to open drawers. It checks on a 5 cm occupancy grid that a 60 cm walkway still connects the door to every piece of furniture. If nothing is free, it searches for moving one or two movable pieces. If that fails too, it explains why and works out the widest version that would fit. Rugs and mats lie flat where they're used (a doormat inside the door, a standing mat at the desk); small things like a vase or lamp go on top of furniture; art goes on a wall, and a TV on a wall or furniture you can see from the bed or sofa. |
| [products/](roomfit/products/) | Deal search. **web** (default): Claude web search finds current deals, then opens each product page to read the exact assembled dimensions and price. Products without listed dimensions are set aside and never guessed. **apify**: an Apify actor discovers deal pages through the Sprites Apify connector, then Claude reads the pages. **demo**: a made-up offline catalog for testing. |
| [agent.py](roomfit/agent.py) | Claude tool-use loop with `find_furniture`, `check_item_fit`, `update_room` ("the wardrobe is built in", "the room is 3.2 m wide") and `show_layout`. Budget labels and fit verdicts come from code, and the agent reports them as-is. |
| [render.py](roomfit/render.py) | Floor-plan PNGs: the new item in orange, moved pieces as dashed ghosts with arrows to their new spots, and the moves written out underneath. |
| [preview.py](roomfit/preview.py) | **See it in my room.** Claude (Haiku) finds the frames of your scan that show the spot, widest view first; an image-editing model paints the product in at real size and changes nothing else. Extra angles are painted to match the first picture. Each picture is made once, kept private, and capped per day. |
| [budget.py](roomfit/budget.py) | Daily spending caps, so a public link can't run the credits dry (see below). |
| [web/](roomfit/web/) | Web UI: upload a video, explore the 3D model, chat with the agent, open any proposed layout in 3D. Each room has its own chat; fix a scan by hand (drag, rotate, remove, flip); delete a room along with its chat, layouts and video. Every visitor's rooms are private to them. |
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
ROOMFIT_ACCESS_TOKEN=pick-a-long-random-string   # optional access code that lifts visitor limits
ROOMFIT_PRODUCT_SOURCE=web
OPENROUTER_API_KEY=sk-or-...                      # optional: turns on "See it in my room"
```

The site is open to anyone, so Claude spend is capped (estimated at list prices). The all-time cap
keeps prepaid credit from running out under steady traffic; the daily caps reset at midnight UTC.
The running totals are kept in `spend.json` in the data folder, so that folder must survive restarts:

| Limit | Default | Setting |
| --- | --- | --- |
| All-time total, across every day (never resets) | $15.00 | `ROOMFIT_TOTAL_CAP_USD` |
| Everyone together, per day | $1.50 | `ROOMFIT_DAILY_CAP_USD` |
| Visitors without a code, together, per day | $0.75 | `ROOMFIT_PUBLIC_CAP_USD` |
| One visitor without a code, per day | $0.30 | `ROOMFIT_VISITOR_CAP_USD` |

People with the access code skip the visitor limits and draw on what's left under the ceiling. Share
it as a link, `https://<your-sprite>/?code=<code>`, and the page remembers it.

Room pictures have their own limits, because they spend image-model credits instead: $0.50 a day in
all (`ROOMFIT_PICTURE_DAILY_CAP_USD`), 3 pictures per visitor (`ROOMFIT_PICTURES_PER_VISITOR`) and 15
with the access code (`ROOMFIT_PICTURES_PER_CODE`). One picture costs about $0.07.

### 4. Deploy

```bash
./deploy/deploy.sh roomfit     # Git Bash on Windows works too
```

This creates the sprite, streams the committed code into it (private repos work), installs
dependencies, registers RoomFit as a Sprite service on port 8080, makes the URL public and
prints it. Open the URL and scan a room (or start with the sample
room).

Logs: `sprite exec -- tail -f /.sprite/logs/services/roomfit.log`

---

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-ant-...               # off a Sprite, use a key directly
uvicorn roomfit.web.app:app --reload --port 8080
pytest                                            # 82 tests, no network or API key needed
```

Set `ROOMFIT_PRODUCT_SOURCE=demo` to try the fit engine and UI against the bundled fake
catalog without spending on web search.

## Filming tips for a good scan

- Start in the doorway, facing into the room. The entrance wall becomes the bottom of the plan.
- Walk slowly along the walls, about 30-60 seconds, holding the phone upright at chest height.
  Walking gives depth; standing in one spot and turning doesn't.
- Show every wall and corner, the floor where it meets the walls, and every door and window.
  Skip close-ups and shots of the ceiling or floor.
- Fill in "What's where, as you walk in" ("Left: a desk. Right: the wardrobe."). It fixes left and right.
- Add one real measurement if you know it ("the window wall is 3.4 m"). It anchors the scale.
- If a piece still lands in the wrong place, **Fix layout** lets you drag it where it belongs.

## Limitations (stated honestly)

- The 3D model is a **box model** (each piece of furniture is a box), not a photo-realistic
  mesh. That is enough for "will it fit", but measurements from a phone video carry roughly
  ±10-30 cm error. RoomFit says so, and flags tight fits with "measure before buying".
- Everything is treated as axis-aligned (parallel to the walls). Angled furniture and
  L-shaped rooms are approximated by their bounding boxes.
- Product dimensions come from retailer listings. Products whose pages don't list dimensions
  are reported as "couldn't verify", never as fitting.
- Prices and deals change fast; the agent reports what it saw at search time.
- Room pictures are illustrations made by an image model from one frame of your video. They
  show the look, not exact measurements; the fit check is what's measured. Making one sends
  that frame to the image model.
- A video filmed by standing in one spot and turning gives the scan little depth to work with,
  and the plan can come out wrong; walk along the walls instead.
