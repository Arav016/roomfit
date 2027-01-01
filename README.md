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

Built for [Fly.io Hacksgiving 2026](https://fly.io/hacksgiving/). It now runs on
**Hugging Face Spaces** and calls Claude with an Anthropic API key. The room pictures use an
image-editing model through OpenRouter (optional).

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
| [products/](roomfit/products/) | Deal search. **web** (default): Claude web search finds current deals, then opens each product page to read the exact assembled dimensions and price. Products without listed dimensions are set aside and never guessed. **apify**: an Apify actor discovers deal pages (needs `APIFY_TOKEN`), then Claude reads the pages. **demo**: a made-up offline catalog for testing. |
| [agent.py](roomfit/agent.py) | Claude tool-use loop with `find_furniture`, `check_item_fit`, `update_room` ("the wardrobe is built in", "the room is 3.2 m wide") and `show_layout`. Budget labels and fit verdicts come from code, and the agent reports them as-is. |
| [render.py](roomfit/render.py) | Floor-plan PNGs: the new item in orange, moved pieces as dashed ghosts with arrows to their new spots, and the moves written out underneath. |
| [preview.py](roomfit/preview.py) | **See it in my room.** Claude (Haiku) finds the frames of your scan that show the spot, widest view first; an image-editing model paints the product in at real size and changes nothing else. Extra angles are painted to match the first picture. Each picture is made once, kept private, and capped per day. |
| [budget.py](roomfit/budget.py) | Spending caps, so a public link can't run the credits dry (see below). |
| [ledger.py](roomfit/ledger.py) | Where the spend totals live: MongoDB when `ROOMFIT_LEDGER_URI` is set, so the caps survive restarts, otherwise JSON files. If the totals can't be read or saved, spending stops until they can. |
| [web/](roomfit/web/) | Web UI: upload a video, explore the 3D model, chat with the agent, open any proposed layout in 3D. Each room has its own chat; fix a scan by hand (drag, rotate, remove, flip); delete a room along with its chat, layouts and video. Every visitor's rooms are private to them. |

---

## Deploy to Hugging Face Spaces

RoomFit runs as a Docker Space on the free CPU hardware. A GitHub Action copies the repo to the
Space on every push to `main`.

### 1. A database for the spend totals

A Space wipes its files on every restart, so the spending caps need somewhere lasting. Create a
free MongoDB Atlas cluster, a database user, and an IP access entry for `0.0.0.0/0` (Spaces have no
fixed address). Copy the connection string and put the database name after `.net/`:
`mongodb+srv://USER:PASSWORD@CLUSTER.mongodb.net/roomfit?retryWrites=true&w=majority`.

### 2. Create the Space

On huggingface.co: **New → Space**, SDK **Docker** (Blank), hardware **CPU basic**, public. Under
**Settings → Variables and secrets**, add these secrets (see [.env.example](.env.example) for all
options):

| Secret | What it is |
| --- | --- |
| `ANTHROPIC_API_KEY` | Claude access. Set a monthly spend limit in the Anthropic Console too. |
| `ROOMFIT_LEDGER_URI` | The MongoDB connection string from step 1 |
| `ROOMFIT_ACCESS_TOKEN` | Optional access code that lifts the visitor limits |
| `OPENROUTER_API_KEY` | Optional: turns on "See it in my room" |

### 3. Connect GitHub

Create a Hugging Face access token with write access to the Space. In the GitHub repo, under
**Settings → Secrets and variables → Actions**, add it as the secret `HF_TOKEN`, and add the
variable `HF_SPACE` with the Space's name, such as `your-username/roomfit`. The next push to `main`
(or **Actions → Sync to Hugging Face Space → Run workflow**) deploys it. The app is at
`https://<your-username>-roomfit.hf.space`.

### Spending limits

The site is open to anyone, so Claude spend is capped (estimated at list prices). The all-time cap
keeps prepaid credit from running out under steady traffic; the daily caps reset at midnight UTC.
The running totals are kept in MongoDB (or in the data folder when `ROOMFIT_LEDGER_URI` isn't set):

| Limit | Default | Setting |
| --- | --- | --- |
| All-time total, across every day (never resets) | $15.00 | `ROOMFIT_TOTAL_CAP_USD` |
| Everyone together, per day | $1.50 | `ROOMFIT_DAILY_CAP_USD` |
| Visitors without a code, together, per day | $0.75 | `ROOMFIT_PUBLIC_CAP_USD` |
| One visitor without a code, per day | $0.30 | `ROOMFIT_VISITOR_CAP_USD` |

People with the access code skip the visitor limits and draw on what's left under the ceiling. Share
it as a link, `https://<your-space-url>/?code=<code>`, and the page remembers it.

Room pictures have their own limits, because they spend image-model credits instead: $0.50 a day in
all (`ROOMFIT_PICTURE_DAILY_CAP_USD`), 3 pictures per visitor (`ROOMFIT_PICTURES_PER_VISITOR`) and 15
with the access code (`ROOMFIT_PICTURES_PER_CODE`). One picture costs about $0.07.

---

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn roomfit.web.app:app --reload --port 8080
pytest                                            # 86 tests, no network or API key needed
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
