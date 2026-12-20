# Media assistant

Ask questions about your own images, videos and audio. Every answer links to the picture or the moment it came from.

## Run it

You need Docker and an [OpenAI API key](https://platform.openai.com/api-keys).

```sh
cp .env.example .env      # then put your key after OPENAI_API_KEY=
docker compose up --build
```

Open **http://localhost:3000** and add files. The ones in `eval/samples` are a good start.

## How it works

```mermaid
flowchart LR
  web[Next.js web app] -- files, questions --> api[FastAPI]
  client[MCP client] -- /mcp --> api
  api -- job --> redis[(Redis)]
  redis --> worker[Worker: ffmpeg + OpenAI]
  worker -- moments + vectors --> mongo[(MongoDB)]
  api --> agent[LangGraph agent]
  agent -- search, saved state --> mongo
  disk[(Local disk)] --- api & worker
```

**The slow work happens once, when a file is added.** The worker splits speech at pauses and transcribes the pieces in
parallel, picks video frames at scene changes and at a steady interval, and describes them. Each result is a *moment*:
text, file, start and end time. A question then only needs a search and one or two short model calls.

**The agent** decides its next step on every turn:

```mermaid
flowchart LR
  agent -- needs facts --> tools[search · read · look closer] --> agent
  agent -- unclear, or sensitive --> gate[pause for the user] --> agent
  gate -- approved --> tools
  agent -- answer, or not in the files --> finalize[check citations] --> done([reply])
  finalize -- no valid citation, once --> agent
```

| Part | Choice | Why |
|---|---|---|
| Local media | Files are copied to `./data`. Only short audio pieces and still frames go to OpenAI, inside the request | Nothing is uploaded to file storage, and responses are sent with `store=false`. OpenAI may still keep abuse-monitoring logs for up to 30 days |
| Search | MongoDB vector and full-text search, merged by rank | Finds both meaning and exact words, such as names and prices, without another database |
| Citations | Times come from our own cuts, not from the model. Ids that do not exist are removed, and an uncited answer is sent back once | A model can misremember a timestamp, but it cannot invent one here |
| Looking closer | The agent can re-examine the original pixels of an image or a time range | Descriptions miss small text and quick events. The tool reports how densely it looked, so "not seen" is not overstated |
| Approval | Needed to remove files and to scan more than 3 minutes of video. Enforced in code, not only in the prompt | Only the button counts as yes; typing "yes" does not |
| History | LangGraph state and messages are in MongoDB | Chats, and approvals still waiting, survive a restart |
| Redis | Job queue, live progress, one answer at a time per chat, query cache | An interrupted indexing job is picked up again |
| Speed | One warm HTTP/2 connection shared by all model calls | Opening connections was the worst delay: it cut the slowest calls from about 15 s to 2.5 s on our network |

**Make a clip.** One click joins the moments an answer cites into a single captioned video to play, download or share:
video segments, recordings shown with their words, and photos. Because every citation is an exact time range, this needs
no extra AI call. ffmpeg does it locally in a few seconds, and the clip is deleted with its chat or source file.

## MCP

Connect any MCP client to `http://localhost:8000/mcp` (streamable HTTP). `eval/mcp_client.py` is a small working example.

It offers `list_media`, `search_media`, `read_media` and `ask`. All are read-only. If a question leads to a deletion or a
long scan, the client is told that a person must approve it in the web app.

## Tests and evaluation

```sh
cd backend && uv run pytest                    # logic, in seconds, no key needed (uses local ffmpeg)
docker compose run --rm eval --repeat 3        # accuracy, citations and speed on the running app
docker compose run --rm --entrypoint "python /eval/mcp_client.py" eval
```

The evaluation asks 25 questions about six sample files: speech, on-screen text, photos, questions across files,
follow-ups, things that are not there, and requests that need clarification or approval. Scoring uses fixed rules, not another model.
**Latest results: [eval/RESULTS.md](eval/RESULTS.md).**

Full runs of the default setting score between 72 and 75 out of 75, because model output varies. In the latest run the three
misses were factually right but broke a rule: one left out a second citation, one answered "not found" without using the
"not in your files" outcome, and one used wording the scorer does not recognise.

Model settings compared during development, 75 answers each. They ran side by side, so times are higher than in the latest results.

| Agent model | Passed | Median answer |
|---|---|---|
| **`gpt-6-luna`, low effort (default)** | 75/75 | 2.6 s |
| `gpt-6-luna`, no reasoning | 75/75 | 2.4 s |
| `gpt-6.1-terra`, no reasoning | 75/75 | 4.4 s (one more run alongside) |

Three samples are scripted, so exact answers and times are known (the voices are AI-generated). The others are public-domain NASA media.
The set is small and was used while building, so read it as a regression check rather than proof of accuracy on any file.

## Limits

- Sounds that are not speech, such as music or alarms, are not recognised, and speakers are not told apart by voice.
- Cutting speech into short pieces gives exact times, but can cost a word here and there in unclear audio.
- Between sampled frames, quick events are only found when the agent looks closer.
- There is no login. All ports listen on this computer only, and requests from other websites are refused.
- Some formats, such as certain MOV or MKV files, can be questioned but not played in every browser.
