# Voice Excavation

[![tests](https://github.com/Im-HyeonBin/voice-memoir/actions/workflows/tests.yml/badge.svg)](https://github.com/Im-HyeonBin/voice-memoir/actions/workflows/tests.yml)

A service that finds one person's voice in scattered recordings (family videos, phone calls, voice memos) and collects it year by year.
It targets the case of recovering the voice of a parent who has died or is too ill to record again, from recordings that already exist.

**Try it: https://voice.lab-it.net** ("Try with example recordings" uses synthetic recordings made from public speech; the interface is in Korean)

- Web service: you upload recordings, they are analyzed on a home server, and everything is deleted one hour after last use ([privacy policy](https://voice.lab-it.net/privacy)). See "Online service" below.
- Local app: all analysis runs on your own computer and no recording leaves it. See "Run" below.

![Choosing a voice with the example recordings and viewing the results year by year](docs/web_demo.gif)

## At a glance

| | |
|---|---|
| Problem | Family recordings mix several voices, TV sound, restaurant noise and phone-call quality. Listening through years of recordings to pick out one person's voice by hand is hard. |
| Method | Speech is cut into 1.5-second pieces and a "voice fingerprint" (speaker embedding) is extracted from each piece and compared with the target's fingerprint. To avoid mixing in relatives with similar voices, each piece is also compared with the other people found in the folder, and only pieces that are clearly closer to the target than to anyone else are kept. |
| Korean | Nine public models were compared on Korean to choose a base model, which was then fine-tuned on 95 Korean speakers with added noise and reverberation. Training ran on a home GPU server (GTX 1070). |
| Overlapping speech | Where two people speak at once, a target-speaker-extraction model pulls out only the target's voice for a second check, and a person confirms the result. This model was also fine-tuned on Korean. |
| Validation | Four synthetic test sets with ground truth for who spoke when (noise, reverberation and speakers not used in training, including trap recordings), and **real recordings**: English meetings (AMI: the same four people in four meetings on different days, 12 people) and Korean YouTube videos (MSDWild: 17 videos, 27 people). 65 automated tests (they also pass in a freshly cloned environment). |
| Limits | Korean real recordings were measured only on 27 people from YouTube videos, and two very similar voices within one recording get mixed. Korean family recordings spanning several years have not been validated yet (a tool to measure this from recordings marked in Audacity, `tools/evaluate_real.py`, is ready). |

**Main results** (synthetic test sets; noise, reverberation and speakers not used in training)

| Item | Before Korean training | After |
|---|---|---|
| Rate of confusing the same and a different person in a noisy restaurant (0 dB), 10 read-speech speakers | 19.2% | **8.5%** |
| Same condition, 40 real lecture speakers (a different recording environment) | 25.0% | **15.7%** |
| Share of the target's speech found in restaurant conversation (auto-discovery, 10 speakers) | 54% | **82%** |
| Share found in conversations with overlapping speech (reference recording + human confirmation) | 72% | **82%** |
| Conversations where the target overlaps 5 dB quieter | 44% | **64%** |
| Time wrongly included in trap recordings with no target | 0 s | **0 s** |

**Real meeting recordings** (AMI, a single far-field microphone, 4.4 hours spoken by 12 people in the second to fourth meetings. Share found / share of other people's voices among what was included)

| Method | At first | After the fixes |
|---|---|---|
| 10-second reference recording | 10% / 0.8% | **62% / 1.3%** |
| Auto-discovery | 61% / 0.9% (all 9-84 voice cards had to be picked) | **62% / 1.4% (one card is enough)** |

About 99% of what was included is the target person. The problem that appeared in real recordings (one person split into dozens to over a hundred voice clusters) and how it was fixed are in "Validation on real recordings" below.
Auto-discovery now needs only one voice card: the app follows other clusters that are clearly the same person as that voice and collects them together.

The "confusion rate" (EER) is the value at which the rate of calling a same-person pair different equals the rate of calling a different-person pair the same. Read it as the number of wrong pairs out of 100; lower is better.

## How it works

```mermaid
flowchart TD
    A["Recording folder<br/>videos, calls, voice memos"] --> B["Read files, estimate dates<br/>detect phone-call quality"]
    B --> C["Speech segments<br/>(Silero VAD)"]
    C --> D["Voice fingerprint<br/>per 1.5 s piece"]
    D --> E[("Scan cache")]
    E --> F{"Whom to find"}
    F -->|auto-discovery| G["Group fingerprints into clusters<br/>listen and choose"]
    F -->|reference recording| H["Reference fingerprint<br/>+ fingerprints with added reverb and noise"]
    G --> I["Candidates -> re-check as 2 s chunks<br/>only when closer than to anyone else"]
    H --> I
    I --> J["Included segments"]
    I --> K["Please-confirm list"]
    E -. speech that was missed .-> L["Target speaker extraction<br/>(overlapping speech)"]
    L --> K
    K -- Yes / No --> I
    J --> M["Group by year, Voice of the Year<br/>zip, segment list CSV"]
```

| Step | What it does | Why |
|---|---|---|
| 1. Folder scan | Reads any format, including video. Dates are estimated from recording metadata, then file name, then file time, and shown with the evidence. Phone-quality recordings are flagged separately. | Devices and apps record format and date differently. |
| 2. Fingerprint per speech piece | Slides a 1.5 s window by 0.75 s over speech and caches a fingerprint for each position. | Several people can share one segment, so speaker changes are followed at 0.75 s resolution. |
| 3. Whom to find | Auto-discovery (listen to voice clusters and choose) or one reference recording. | A person who has died may have no clean reference recording. |
| 4. Two-stage search | Takes generous candidates from 1.5 s pieces, then re-checks them as 2 s chunks. A chunk is kept only if it is clearly closer to the target than to the other voices in the folder (the competitors). | Short-piece scores fluctuate and easily capture similar relatives. Comparison with competitors is the key device that rejects a similar-sounding uncle. |
| 5. Overlapping segments | For missed speech that is at least slightly similar, target speaker extraction pulls out only the target's voice, which is re-checked and, if it passes, added to the confirmation list. It is not included directly. | A fingerprint of overlapping speech mixes two voices and resembles neither well. |
| 6. Human confirmation | Asks about segments that fall just short of the threshold but are closer to the target than to anyone else. "Yes" is added to the reference fingerprint, "No" to the competitors, and the search runs again. | A person can immediately tell what the machine finds ambiguous. |
| 7. Collect by year | Download a zip with the "Voice of the Year" (the clearest segments of each year, joined within 30 seconds), per-segment audio and a source list (CSV). | The source offsets are kept so the surrounding audio can be located and listened to again. |

Features that prove a recording is genuine, and voice-pitch analysis, were left out. There is no way to know whether the original was tampered with, and the pitch of a few seconds of speech varies with the device and environment, so it cannot be guaranteed.

## Screens

The web service with the example recordings. In the waveform, green is the target and gray is other people.

| Choosing a voice | The voice found year by year | Phone |
|---|---|---|
| ![Choosing a voice](docs/screenshots/web_1_pick.png) | ![By year](docs/screenshots/web_2_result.png) | ![Phone](docs/screenshots/web_3_mobile.png) |

The local app (Streamlit) with the hard test set (9 recordings, 2016-2025) loaded.

| Loading a folder and choosing a voice | The voice found year by year and the confirmation list |
|---|---|
| ![Choosing a voice](docs/screenshots/1_folder_and_voices.png) | ![By year](docs/screenshots/2_results_by_year.png) |

![Segment list](docs/screenshots/3_download_list.png)

The screens and the animation at the top were captured by `tools/web_screenshots.py` (web service) and `tools/screenshots.py` and `tools/demo_gif.py` (local app), which click through the real interface in headless Chrome.
A demonstration of the local app is in [docs/demo.gif](docs/demo.gif).

## Run

```bash
git clone https://github.com/Im-HyeonBin/voice-memoir && cd voice-memoir
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt -c web/requirements.txt
.venv/bin/streamlit run app.py          # interface (http://localhost:8501)
```

The same process can run from the command line. Voice numbers differ per folder, so list them first.

```bash
.venv/bin/python cli.py ~/family_recordings                                   # list the voices in the folder (saves samples)
.venv/bin/python cli.py ~/family_recordings --pick 4 --person father          # collect the chosen voice year by year
.venv/bin/python cli.py ~/family_recordings --reference reference.m4a --person father
.venv/bin/python cli.py ~/family_recordings --pick 4 --transcribe             # include transcription (optional)
```

Results are saved to `exports/` as `<name>_<year>_voice_of_the_year.wav/.m4a` and `<name>_segment_list.csv`.

One of three speaker-fingerprint models is chosen. The Korean fine-tuned models are not downloadable; train them yourself as in "Rebuild" below. Without them the pre-training model is used.

| `VM_MODEL` | Model | License |
|---|---|---|
| (default) `voxblink2_samresnet34_ko` | SimAM-ResNet34 fine-tuned on Korean. Most accurate | Non-commercial (terms of the base model's training data) |
| `ecapa_ko` | ECAPA-TDNN fine-tuned on Korean | Commercial use allowed (attribution) |
| `voxblink2_samresnet34_ft` / `ecapa` | Public models before fine-tuning (downloaded on first run) | Non-commercial / Apache-2.0 |

```bash
VM_MODEL=ecapa_ko .venv/bin/streamlit run app.py
```

## Online service

A web service (`web/`) where you upload recordings in a browser is published at https://voice.lab-it.net. The server is FastAPI,
the interface is hand-written HTML, CSS and JavaScript without a framework, and the analysis uses the same `vm/` code as the local app.
It runs in a container on a home server (a Proxmox virtual machine with 3 CPUs) and is reachable from outside only through a Cloudflare tunnel.

```bash
.venv/bin/uvicorn web.server:app --port 8600     # http://localhost:8600
```

| Step | What it does |
|---|---|
| Upload | Files are sent in 8 MB pieces (under Cloudflare's 100 MB request limit). The file time is also sent, for use when the recording date cannot be found elsewhere. |
| Scan | One worker thread queues sessions and computes one session at a time. The page asks for progress and queue position every 0.8 s. |
| Choose and search | Listen to voices and choose, reference recordings, "is this the same person?" questions, Yes / No / undo, five inclusion thresholds, view by year or by date. |
| Fix | A recording whose date is missing or wrong can have its date edited (this changes only the grouping by year, without searching again). Recordings can still be added or removed after scanning. |
| Download | The yearly audio, per-segment audio and the segment list CSV in one zip. |

Safeguards for uploaded recordings (all tested in `tests/test_web.py`)
- Each session has its own folder (permissions 700/600, readable only by this process). It is deleted whole 1 hour after last use (3 hours even if in use, 10 minutes for an empty session with no upload), when "Delete now" is pressed, and when the server restarts. If deletion fails it is retried during cleanup. Extraction results are also cleared from memory, and the container uses no swap. Session addresses are unguessable random values (192 bits).
- Limits apply to file type (extension and the duration read by ffprobe), count (30 files), total size (1 GB), total audio length (30 minutes) and the size of each piece received. Paths are stripped from uploaded file names so nothing is written outside the session folder.
- ffmpeg and ffprobe are restricted to recording-format demuxers and the local-file protocol (`SAFE_INPUT_OPTS` in `vm/audio.py`). This prevents an attack that uploads a playlist (HLS) file disguised as video to read other files on the server. Decoding stops after 5 minutes at a time, and files that misreport their length are not decoded past 31 minutes.
- Segments in listen and Yes / No requests must lie inside the recording and be at most 120 s. The job queue length, total concurrent sessions, concurrent sessions per client address (3) and session creations (12 per hour) are limited, and the zip is rebuilt only when results change.
- Plain http is redirected to https and HSTS is sent. The download button fetches the file and saves it through a temporary address, so the session address does not remain in the browser's download history.
- A Content-Security-Policy allows only this server's own resources, and the fonts (Pretendard and Gowun Batang, SIL OFL) are subset to 2,350 common Hangul characters and served from here, so no visitor information goes to another company such as a font CDN. No access log is kept.
- The container (`Dockerfile`, `deploy/compose.yml`) runs as an unprivileged user with a read-only file system, all capabilities dropped, and memory, CPU and process-count limits. The port is open only on 127.0.0.1 and published only through the Cloudflare tunnel. Model weights are mounted read-only rather than baked into the image.
- GitHub Actions (`.github/workflows/uptime.yml`) checks hourly that the service responds, and fails with a notification after three consecutive failures.
- New outgoing connections from the container to the internet, the home LAN and the server itself are blocked (`deploy/egress.sh`, re-applied after reboot by `deploy/voice-egress.service`). The base image and ffmpeg security fixes are pulled and rebuilt weekly (`deploy/refresh.sh`), and Dependabot reports new package versions.

"Try with example recordings" uses five synthetic recordings built only from public speech (five Zeroth-Korean speakers and English speakers from LibriSpeech and VOiCES, all CC BY 4.0)
(`tools/make_public_demo.py` -> `deploy/demo/`). The speaker most similar to the target was deliberately included as an "uncle".
Checked against the ground truth, both a 7-second reference recording and a single chosen voice card found 94% of the target's speech and included no other person.

Uploading 28 minutes of recordings (18 minutes of speech, 10 files) to the server (3 CPUs) took 3 min 20 s to scan, 2 min 24 s to search with a chosen voice, and 5 min 16 s to search with a reference recording, with peak memory under 1 GB (`tools/measure_web.py`). The total recording length is capped at 30 minutes so the longest wait stays under about 10 minutes, and the page shows a remaining-time estimate based on these values.

## Automated tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest          # about 1 minute
```

- 61 tests that run without a model: a fake engine that decides speakers from the sound values runs the whole search flow (candidates -> chunk check -> competitor comparison -> overlapping segments -> applying human confirmation) and checks merging of fragmented clusters, following "clearly the same person" for reference recordings and auto-discovery (auto-discovery follows only from the longest-speaking voice), that choosing segments to listen to does not slow down as recordings grow longer, recomputation from a cache that was interrupted while being written, that the scan worker's death does not stop the computation, date estimation, grouping by year, CSV, the extraction-model cache, and scoring on real recordings.
- 4 tests that run with the real model. They check that accuracy on the hard set does not fall below the recorded value, that nothing is included in trap recordings, that stricter settings do not increase wrongly included time, that clicking through the interface from start to end causes no errors and really loads the chosen folder, and that the scan-worker process does not re-run the interface file. They are skipped when the weights or the test sets are missing.
- 44 tests for the online service: with a fake engine they drive upload (in pieces) -> scan -> choose -> results by year or date -> Yes / No / undo -> change thresholds -> zip through the API, and check each safeguard above (file names with paths, out-of-order pieces, silent files, the recording-length limit, a playlist disguised as video, segments outside the recording, cleanup of old sessions, removal of sessions left over at restart, limits on queue, sessions and session creations, security headers, no outside resources, out-of-range confirmation segments, cleanup of empty sessions, retrying deletion after a failure, cleanup of extraction results, the decoding length cap, https redirect and HSTS, interface file version, downloads without the session address, and file permissions).
- They also all pass after installing and running in a freshly cloned empty environment (Ubuntu 24.04, Python 3.12, CPU torch; only tests that need the weights are skipped). On GitHub, `.github/workflows/tests.yml` runs the same steps.

## Measuring on real recordings

To measure on real family recordings instead of the synthetic test sets, put a ground-truth file next to each recording that marks where the target speaks.
Open the recording in Audacity, drag a region, add a label with Ctrl+B and use "Export Labels" (RTTM, as used in speaker-diarization research, is also read).
For a recording that does not contain the target, leave an empty ground-truth file.

```bash
.venv/bin/python tools/evaluate_real.py ~/family_recordings --reference reference.m4a
.venv/bin/python tools/evaluate_real.py ~/family_recordings --auto
```

To measure on public real recordings (see "Validation on real recordings" below):

```bash
.venv/bin/python tools/fetch_data.py ami          # 12 AMI meetings and ground truth (about 0.7 GB)
.venv/bin/python tools/evaluate_ami.py --all-levels
```

Whatever is changed, all seven test sets (example, hard set, noisy places, overlapping speech, public example, real meetings, real Korean video) are measured again
and set side by side with the values from before the change; a change is not adopted if any one cell gets clearly worse (about 17 minutes in total on the server GPU).

```bash
.venv/bin/python tools/scoreboard.py run new_version       # output and summary in bench/scores/new_version/
.venv/bin/python tools/scoreboard.py compare baseline new_version
```

## Speaker fingerprint model

### Choosing a base model

Nine public models were tested on Korean (`tools/korean_sv.py`, 10 Korean speakers and 457 sentences from the Zeroth-Korean test set). Rate of confusing the same and a different person:

| Model | Whole sentence | 2 s piece | 2 s + poor quality |
|---|---|---|---|
| ECAPA-TDNN (VoxCeleb) | 0.6% | 3.2% | 10.4% |
| CAM++ Chinese-English (3D-Speaker) | 0.5% | 1.4% | 8.6% |
| **SimAM-ResNet34 (VoxBlink2 fine-tuned)** | **0.1%** | **1.1%** | **7.4%** |

On clean sentences even models trained mostly on English make few errors. The difference appears on the short, poor-quality pieces the app actually judges (the other models are in `bench/korean_sv_round1.txt`).
In the app, CAM++ found more but included 2-4 times more of the similar uncle and TV sound (`bench/compare_models_round1.txt`, `bench/tune_campplus.txt`), so SimAM-ResNet34 was chosen.

The "similarity" scale differs between models, so every threshold was converted using the score at which different-person pairs on 2 s Korean pieces exceed it at the same rate as with ECAPA (`tools/calibrate.py`, for example ECAPA 0.45 -> 0.578).

### Korean fine-tuning

`tools/finetune.py`. The model is taught to produce the same fingerprint that the pre-training model extracts from a clean 2 s piece even when noise, babble, room reverberation or phone quality is added to the same piece
(keeping the fingerprint space the same as the original model), with a little extra training to tell Korean speakers apart. The early layers are frozen and only the later layers are trained.

- Training data: 95 of the 105 speakers in the Zeroth-Korean training set (10 held out for validation), 51.7 hours
- Sounds added in training: 60,000 simulated room reverberations and 843 point noises from RIRS_NOISES, babble made by overlapping 3-6 training speakers, and phone quality
- Sounds used for testing (not used in training): real DEMAND noise recordings (cafe, restaurant, living room, square, bus) and 325 measured room reverberations
- Test speakers (not used in training): 10 Zeroth test speakers (read speech) and 40 Pansori-TEDxKR speakers (real lectures, a different recording environment)

**Confusion rate on noise and reverberation not used in training** (`tools/condition_sv.py`, clean 2 s <-> 2 s with the condition added, `bench/server/condition_sv_ko.txt`)

| Condition | Read speech (Zeroth), before -> after | Real lectures (Pansori), before -> after |
|---|---|---|
| Clean | 1.1% -> 0.9% | 7.7% -> 6.4% |
| Cafe 5 dB | 4.7% -> 1.9% | 11.1% -> 7.9% |
| Restaurant 0 dB | 19.2% -> 8.5% | 25.0% -> 15.7% |
| Living room 5 dB | 2.3% -> 1.4% | 8.8% -> 7.1% |
| Far away (measured reverberation) | 3.2% -> 1.5% | 9.7% -> 7.5% |
| Far away + square 5 dB | 5.9% -> 2.5% | 12.8% -> 9.2% |

Training all layers, and training with noisier conditions, were also tried. They were a little better in the noisy conditions of the read-speech corpus, but similar or worse on the real-lecture corpus, and
they increased the wrongly included time in the whole app, so the model that trained only the later layers was chosen (`bench/server/condition_sv_ko2.txt`, `ko3.txt`, `eval_cond_ko2.txt`, `ko3.txt`).
Of the five threshold levels, the default was moved one step stricter than the converted value. On the condition set the amount found is nearly the same and the wrongly included time falls to between one third and one fifth.
The threshold for treating a voice as "clearly the same person" as the reference recording (0.76) was set a little above the value (0.74) at which a different person's voice came closest to the reference recording in the test sets; ambiguous voices below it are asked about.

### Commercial use: ECAPA fine-tuned on Korean

The default model can be used only non-commercially because of the training data of its base model (VoxBlink2). For the service, ECAPA-TDNN (Apache-2.0), which allows commercial use, was
trained in the same way (`tools/finetune.py --base ecapa`, all layers, 6 epochs, `bench/server/finetune_ecapa_ko.txt`). All of its training data also allows commercial use.

| Test | ECAPA before | **ECAPA Korean fine-tuned** | Default model (non-commercial) |
|---|---|---|---|
| Confusion rate: 2 s piece | 3.2% | **2.0%** | 0.9% |
| Confusion rate: 2 s + poor quality | 10.1% | **5.9%** | 2.9% |
| Confusion rate: restaurant 0 dB, read speech | 18.5% | **11.0%** | 8.5% |
| Confusion rate: restaurant 0 dB, real lectures | 22.3% | **20.0%** | 15.7% |
| Condition set, reference recording | 78% / 0.5 s | **88% / 0.5 s** | 90% / 1.1 s |
| Condition set, auto-discovery | 85% / 3.9 s | **91% / 2.4 s** | 95% / 2.2 s |
| Hard set, reference recording / auto-discovery | 66% / 1.2 s, 62% / 1.2 s | **72% / 1.1 s, 75% / 1.7 s** | 75% / 1.7 s, 73% / 1.7 s |
| Real meetings (AMI), reference / reference + confirmation / auto | | **23% / 46% / 65%** | 62% / - / 62% (one card) |

(`bench/server/korean_sv_ecapa_ko.txt`, `condition_sv_ecapa_ko.txt`, `final_cond_ecapa_ko.txt`, `eval_hard_ecapa_ko_final.txt`, `eval_cond_ecapa_base_v2.txt`, `final_ami_ecapa_ko.txt`)

For the whole app, the amount found grew while the wrongly included time stayed the same or fell, and the difference was largest in restaurant conversation (reference recording 34% -> 61%, auto-discovery 48% -> 74%).
The confusion rate fell a lot on read speech but only a little on real lectures (a different recording environment).
The candidate threshold was left at the converted middle level (0.338) and only the inclusion threshold was moved one step stricter (0.489 -> 0.539), the same as choosing "slightly strict" in the app.
Compared with using the converted values as they are, the amount found is nearly the same (reference 88% -> 88%, auto 93% -> 91%) and the wrongly included time falls from 0.9 to 0.5 s and from 4.6 to 2.4 s (`eval_cond_ecapa_ko_level2.txt` -> `final.txt`).
Raising the candidate threshold as well shifted the 2 s chunk boundaries and increased the wrongly included time in the reference method to 2.0 s (`eval_cond_ecapa_ko_v2.txt`). These values were chosen by looking at the condition set.

On the overlapping-speech set (`eval_overlap_ecapa_ko_final.txt`), extraction plus confirmation found 85% / 91% of overlapping conversations and 71% / 84% of quietly overlapping ones (reference / auto), more than the default model.
However, the auto method wrongly included 2.0 s in one trap recording. Two small clusters among the chosen voice clusters had 20-25% of another person's (A's) voice mixed in,
and a 2 s stretch where A and B overlap exceeded that threshold (`trap_diag_ecapa_ko.txt`). This model splits one person into more clusters (4.6 on average, versus 3.3 for the default model), which makes such mixed clusters more likely.
It also asks "Is this the same person?" about 10 voices for 10 speakers, more than the default model (5).

The "merging fragmented clusters" and "following clearly-the-same-person" steps added to the default model during validation on real recordings are turned off for this model (`merge` and `chain` in `calibration.json`).
Turned on, they found more in real meetings (reference 57%, auto 66%) but chained other people together on the synthetic sets, wrongly including 63 s with the reference method on the condition set
and 22.7 s on the overlapping-speech trap (`bench/server/ecapa_ko_merge_chain_on_*.txt`). The "clearly the same person" threshold of this model (0.64) appears
not to separate clusters of the same person from clusters of different people well enough.

### Overlapping speech (target speaker extraction)

`vm/tse.py`. ESPnet's TD-SpeakerBeam (public weights trained on English LibriMix, CC BY 4.0) was ported to run without ESPnet (output difference 0 from the original),
and fine-tuned on sounds mixed from 95 Korean speakers overlapping (`tools/finetune_tse.py`, 12 epochs). The target's 4 s is mixed with 1-2 other people (-6 to +6 dB, sometimes only partly overlapping),
with room reverberation added to 30% and noise to 30% (training sounds only). On 10 held-out speakers the voice-extraction quality (SI-SNR improvement) went from 5.4 dB to 8.1 dB.

**Overlap test** (`tools/overlap_bench.py`, 10 test speakers, the middle 2 s of a 4 s mixture judged with the same threshold as the app)

| Condition | Mixed sound as is | Extraction with public weights | Extraction fine-tuned on Korean |
|---|---|---|---|
| Clean, same level | 45.0% | 88.3% | **89.2%** |
| Clean, target 5 dB quieter | 5.0% | 78.3% | **86.7%** |
| Room reverberation + cafe noise, same level | 27.5% | 29.2% | **50.8%** |
| Room reverberation + cafe noise, 5 dB quieter | 3.3% | 16.7% | **34.2%** |
| Two people overlapping with no target (rate of wrong output) | 0.0% | 0.8% | 0.8% |

**Whole app** (`bench/overlap/`, `tools/evaluate_overlap.py`, totals for 10 speakers. Share found / wrongly included time. "Confirmation" assumes the confirmation list was answered correctly)

| Recording | Reference: confirmation only | Reference: extraction + confirmation | Auto: confirmation only | Auto: extraction + confirmation |
|---|---|---|---|---|
| Quiet conversation | 100% / 0 s | 100% / 0 s | 100% / 0 s | 100% / 0 s |
| Overlapping conversation (same level, half or fully simultaneous) | 71% / 0 s | **82%** / 0.4 s | 74% / 0 s | **85%** / 0.4 s |
| Quietly overlapping conversation (5 dB quieter) | 44% / 0.3 s | **64%** / 0.9 s | 44% / 0.2 s | **70%** / 1.2 s |
| Trap (overlap with no target) | 0 s | 0 s | 0 s | 0 s |

The confirmation list received 49-59 segments for 10 speakers, and none of them was not the target (`bench/server/final_overlap_ko.txt`).
On clean overlap the result is similar to the public weights (`bench/server/eval_overlap_pretrained.txt`), and Korean fine-tuning is much better when there is room reverberation.
Without human confirmation these segments are not included.

Speech separation (SepFormer-WHAMR) was not adopted because it could not recover fully simultaneous speech (`bench/server/sep_test.txt`).
Raising the similarity floor for extraction candidates reduces the number of extractions but also the amount found (`bench/server/eval_overlap_floors.txt`), so the value that finds the most is used,
and results are cached so the same segment is not extracted twice. Extraction takes 0.5 s per 4 s on the Mac GPU and 1.2 s on the CPU, and an hour of speech needs about 3 more minutes on the Mac GPU.
It can be turned off with "Also find overlapping speech" on the left of the interface, and phone-quality recordings are skipped because they are a condition the extraction model was not trained on.

### Rebuild

On a computer with a GPU (about 10 GB of training data):

```bash
python tools/fetch_data.py demo train test tse      # download the public data from its original sources
python tools/prep_zeroth.py                         # unpack into training files
python tools/finetune.py --train-from layer3 --batch 32 --epochs 2 --out voxblink2_samresnet34_ko
python tools/finetune.py --base ecapa --epochs 6 --batch 32 --lr 5e-5 --out ecapa_ko
python tools/calibrate.py ecapa_ko && python tools/same_person_stats.py ecapa_ko --write   # thresholds
python tools/finetune_tse.py                         # target speaker extraction (in an environment with ESPnet installed)
```

Training saves every epoch and continues with `--resume`. The training server (a Proxmox virtual machine with the GPU passed through) once stopped entirely
during long uninterrupted training, so training runs one epoch at a time with a 5-minute rest in between.

## Test sets and accuracy

Measured on sets with ground truth (who spoke when). All are synthetic sets built by joining real human recordings and adding conditions.

| Set | Tool that builds it | Contents |
|---|---|---|
| Demo `demo_library/` | `tools/make_demo_library.py` | 5 recordings, 3 min 18 s: room noise, video, phone-call quality, a recording without the target, and three kinds of date evidence |
| Hard set `bench/hard/` | `tools/make_hard_benchmark.py` | 9 recordings, 3 min 37 s: a living room with the TV on, a distant echoing video, overlapping speech, 8 kbps messenger audio, a noisy restaurant, alternating 2 s turns with a similar-sounding uncle, compressed calls, and 2 traps |
| Condition set `bench/cond/` | `tools/make_cond_benchmark.py` | 10 Zeroth test speakers x 7 conditions (quiet room, cafe 5 dB, restaurant 0 dB, living-room TV, far away, far away + square, trap). Only noise and reverberation not used in training |
| Overlapping-speech set `bench/overlap/` | `tools/make_overlap_benchmark.py` | 10 speakers x 4 (quiet conversation, overlapping conversation, quietly overlapping conversation, trap) |

The target in the demo and hard sets is the creator's own voice (33.8 s, cut into pieces; not included in the repository, and public Korean speakers are used instead if it is absent),
and the uncle and cousin roles were deliberately given to the public speakers whose voices are closest to the target.

**Hard set**, default threshold, speech-only basis excluding pauses between sentences (`python tools/evaluate.py --set hard [--model ...]`)

| Method | Korean fine-tuned model (default) | Before training (VoxBlink2) | ECAPA Korean fine-tuned | ECAPA before training |
|---|---|---|---|---|
| 7 s reference recording | **75% / 1.7 s** | 66% / 0.7 s | 72% / 1.1 s | 66% / 1.2 s |
| Auto-discovery | **73% / 1.7 s** | 66% / 0.7 s | 75% / 1.7 s | 62% / 1.2 s |

(`bench/eval_hard_ko_v2.txt`, `bench/eval_hard_voxblink2_samresnet34_ft_v2.txt`, `bench/eval_hard_ecapa_v2.txt`, `bench/server/eval_hard_ecapa_ko_final.txt`)
Korean fine-tuning increased the amount found, but on this small set it also increased the wrongly included time from 0.7 s to 1.7 s. The extra second comes from the noisy restaurant recording,
where pauses between sentences were included along with the speech (babble runs through the whole file, so pauses also count as wrongly included). In the two trap recordings every model scores 0 s.

**Condition set**, totals for 10 speakers, default threshold (`tools/evaluate_cond.py`, `bench/server/final_cond_ko.txt`; before training in `bench/server/eval_cond_ft_base_v2.txt`). Share found / wrongly included time

| Condition | Reference recording | Reference + answered "Is this the same person?" | Auto-discovery | Auto-discovery, before training |
|---|---|---|---|---|
| Quiet room | 100% / 0 s | 100% / 0 s | 100% / 0 s | 100% / 0 s |
| Cafe 5 dB | 97% / 0.1 s | 98% / 0.1 s | 98% / 0.1 s | 96% / 0.1 s |
| Restaurant 0 dB | 75% / 0 s | 81% / 0 s | 82% / 0 s | 54% / 0 s |
| Living-room TV | 84% / 0.6 s | 84% / 0.6 s | 87% / 3.5 s | 87% / 3.6 s |
| Far away | 99% / 0 s | 99% / 0 s | 98% / 0 s | 100% / 0 s |
| Far away + square | 98% / 0.1 s | 98% / 0.1 s | 98% / 0.1 s | 93% / 0.1 s |
| Trap (no target) | 0 s | 0 s | 0 s | 0 s |

In the reference method, "Is this the same person?" was asked about 5 voices for 10 speakers. Because of the cluster merging added after the real-recording validation, the wrongly included time in auto-discovery's living-room TV rose from 2.0 s to 3.5 s (the rest are the same or better; compare with `bench/server/eval_cond_ecapa_ko_level2.txt`).

- Speed (first scan of 83 minutes, `bench/speed_round2.txt`): about 2 min 30 s on the Mac GPU for the default model (33 times real time) and about 57 s for ECAPA (88 times). From the second scan the cache is read directly.
- The effect of human confirmation was simulated with `tools/review_sim.py`.

## Validation on real recordings (AMI meetings)

Synthetic sets alone cannot show how the app behaves on real recordings, so it was measured on public real recordings that have ground truth for who spoke when.
Among Korean conversation recordings, none was found that had speaker labels and could be downloaded directly, so the English meeting corpus AMI (CC BY 4.0) was used.
The group that published a Korean speaker-diarization model also states that labeled Korean diarization data is practically absent and that they trained on synthetic data ([batispeak-diarize](https://huggingface.co/batiai/batispeak-diarize)); MSDWild, which contains Korean, did not state clearly how to download it or its terms of use,
and AI Hub data must be requested with one's own account. Marking family recordings and measuring them with `tools/evaluate_real.py` is the remaining way to get Korean real recordings.
This test does not look at the effect of Korean fine-tuning; it looks at how the app behaves when real conversation is recorded with a single microphone in the middle of a room.

| Item | Contents |
|---|---|
| Recordings | Three groups of the test split (ES2004, IS1009, TS3003). In each group the same four people hold four meetings on different days, 20-40 minutes each, with a microphone in the middle of the room (Array1-01) |
| Target | The 12 people, one at a time. The four meetings of one group are treated as one "recording folder" |
| Reference recording | A stretch of just over 10 seconds in the first meeting where only that person speaks |
| Auto-discovery | Chooses every voice cluster in which that person's speech makes up more than half (imitating a person listening and choosing) |
| Scoring | The first meeting, from which the reference recording was cut, is excluded; the other three meetings are scored (4.4 hours of the target's speech). 0.25 s on either side of ground-truth boundaries is excluded |

On the first measurement, auto-discovery found 61% but the reference method only 10% (`bench/server/eval_ami_ko.txt`). There were two causes.

1. **One person was split into dozens to over a hundred voice clusters.** Four meetings of four people produced 157-276 clusters (on the synthetic sets one person yields 1-3).
   In long meetings recorded from a distance, even 1.5 s pieces of the same person are less similar to each other.
2. **The reference method treats only clusters "clearly the same" as the reference recording as the same person and treats the rest as competitors.** Most of the person's own fragmented clusters became competitors
   and blocked their own voice.

Two things were added. Both reuse the existing "clearly the same person" threshold (same_person_sure), so no newly fitted number was introduced.

- **Merging fragmented clusters**: clusters are merged when the average similarity between their representative fingerprints exceeds that threshold (`_merge_fragments`). Clusters went from 702 to 424.
- **Following clearly-the-same-person**: a cluster clearly the same as one that is clearly the same as the reference recording is also treated as the same person (`SURE_CHAIN`). Auto-discovery likewise follows from the longest-speaking of the chosen voices (`follow_same_person`).

To choose the method, three ways of merging using the stored cluster representatives (average, complete, single) were simulated first (number of clusters per person, share of other people mixed in),
and two candidates were measured on both real meetings and the synthetic sets (`bench/server/merge_*`, `chain_*`, `sc_*`).

| Method (share found / other people among what was included) | At first | Merging only | Merging + following |
|---|---|---|---|
| 10-second reference recording | 10% / 0.8% | 15% / 0.9% | **41% / 1.2%** |
| Reference + answered "Is this the same person?" | 36% / 1.1% | 34% / 1.1% | **49% / 1.4%** |
| Auto-discovery: choosing all of that person's cards | 61% / 0.9% | 61% / 1.0% | **61% / 1.1%** |
| Auto-discovery: choosing only 1 card | 9-84 cards to choose from | | **62% / 1.4%** (the app follows 3-62 clusters per person) |

(`bench/server/merge_none_ami.txt`, `merge_average_0_ami.txt`, `follow2_ami_ko.txt`)
At first, auto-discovery followed from all chosen voices, but it chained from a small cluster with a little of another person's voice mixed in toward that other person,
which raised the share of other people among what was included to 11.4% (`follow_allseeds_ami_ko.txt`). Following only from the single longest-speaking voice brought it back to 1.1%.
The interface shows the note "We also found voices that appear to be the same person" and a "Search with only the chosen voice" button.
Clicking through a real meeting folder (TS3003, 4 recordings, 2 hours) in the interface gives 80 voices; choosing the longest one follows 37 and finds 27 min 6 s,
and "Search with only the chosen voice" finds only 1 min 2 s. On a Mac (M1) the first load took about 4 minutes and the search about 7 minutes (including finding overlapping speech).
On the synthetic sets the condition-set reference method improved from 90% to 93%, overlapping speech, the hard set and the demo were nearly the same, and every trap recording stayed at 0 s
(the same after adding following to auto-discovery; `follow2_cond_ko.txt`, `follow2_overlap_ko.txt`, `follow2_hard_ko.txt`, `follow2_demo_ko.txt`).
The only thing that got worse is the living-room TV in the condition set for auto-discovery (wrongly included time 2.0 s -> 3.5 s).

**By threshold level** (`final_ami_ko.txt`; for 1 card, `follow_allseeds_ami_ko.txt` (same as now because there is one starting point); the interface's "How sure before including?"): share found / other people among what was included

| Method | Lenient | Slightly lenient | Normal (default) | Slightly strict | Strict |
|---|---|---|---|---|---|
| Reference recording | 44% / 1.8% | 43% / 1.5% | 41% / 1.2% | 36% / 0.9% | 27% / 0.7% |
| Reference + confirmation | 53% / 2.1% | 52% / 1.8% | 49% / 1.4% | 42% / 1.0% | 31% / 0.9% |
| Auto-discovery (1 card) | 67% / 2.0% | 66% / 1.7% | 62% / 1.4% | 53% / 1.0% | 38% / 0.8% |

(The two reference-recording rows are the values before adding "Following from the most similar voice" below.)

The default favors keeping other people's voices out of a collection of a parent's voice. In real meetings even one step more lenient keeps other people within 2%,
so for long, distant recordings choosing more leniently is better.

**Making the reference method find more**: up to this point the reference method (41%) found less than auto-discovery (62%), because a short reference recording was not
"clearly the same" as that person's clusters recorded on other days, so following never started. Three options were measured (on a Mac; the baseline on the Mac is also 41%, the same as on the server).

| Reference method (real meetings, 12 people) | Share found / other people among what was included |
|---|---|
| Until now (10 s) | 41% / 1.2% |
| A 30-second reference recording | 58% / 1.4% |
| **10 s + following from the most similar voice (current)** | **62% / 1.4%** |

When the voice most similar to the reference recording exceeds the "same person" threshold (same_person), following starts from that voice (`REF_SEED_TOP`). The share of other people was at most 3.3% for every person,
and the results for the hard set (the similar uncle stays at 0.5 s), the demo, the condition set, overlapping speech and real Korean video did not change (`bench/refexp_mac_*.txt`, `bench/seedtop_*.txt`).
The interface hint was also changed to "about 30 seconds finds more".

**Not following from short clusters**: testing silero-vad 6.3 exposed a weak point of following. After the speech segments changed slightly,
for one person a 6-second cluster in which two people's voices overlapped was accepted as similar to the reference recording, and following then jumped from it to another person's large cluster (373 s),
including 18 minutes of that person's voice; for another person the most similar cluster was 5 seconds long, so following never started and nothing was found
(`tools/diag_chain.py` prints, for each cluster judged the same person, the reason and its true owner). Short clusters have unstable representative fingerprints and easily mix in overlapping speech.
Clusters shorter than 8 seconds are therefore still treated as the same person but are not followed from, and the "most similar voice" is chosen among clusters of 8 seconds or more (`CHAIN_MIN_SEC`).
Of 0, 5, 8, 10, 15 and 20 seconds, 8 s fixed both cases while missing the fewest of that person's clusters.

| Real meetings, reference method (share found / wrongly included time / other people among what was included) | Before the change | After |
|---|---|---|
| Speech segments in use now (silero-vad 6.2.1) | 62% / 2.3 min / 1.4% | **62% / 2.1 min / 1.3%** |
| When segments shift (measured with silero-vad 6.3) | 57% / 19.8 min / 11.7% | **62% / 2.1 min / 1.3%** |
| Reference + answered "Is this the same person?", 6.3 segments | 62% / 20.1 min / 11.1% | **68% / 2.8 min / 1.5%** |

On the other six sets and on auto-discovery the numbers were unchanged for both segmentations (`bench/scores/`).

**Remaining problem**: even after merging, in real meetings one person is split into 9-84 clusters. Choosing only 1 card makes the app follow and expands only the 9 who speak most, but the collapsed list is long.
Following from voices answered "same person" to "Is this the same person?" reached
65%, but for one person who answered about a voice with many other people mixed in, 54% of what was included belonged to other people and the overall share rose to 11%, so it was not adopted
(`bench/server/answered_ami_ko.txt`). Unlike auto-discovery's starting point (the longest-speaking voice), a voice that was answered is not guaranteed to be clean.
Short replies (under 1 second) are deliberately not included; they are about 5% of speech in real meetings.

## Validation on real Korean video (MSDWild)

To measure on real recordings spoken in Korean as well, MSDWild, a diarization dataset of real YouTube videos with ground truth for who spoke when, was used.
It is research data, so its consent terms (research use, no redistribution, citation) are followed, and the sound and ground truth are not in the repository; only totals are given
(Liu et al., "MSDWild: Multi-modal Speaker Diarization Dataset in the Wild", Interspeech 2022).

| Item | Contents |
|---|---|
| Choosing Korean videos | The 3,143 videos have no language label, so the first 30 seconds were used to sort by language (faster-whisper small, Korean probability of 0.8 or more: 54 videos) |
| Target | People who speak more than 20 seconds and have more than 8 seconds of solo speech: 27 people in 17 videos (about 9 minutes of the target's speech) |
| Method | One video is treated as one recording folder. The reference recording is just over 10 seconds of that person speaking alone (excluded from scoring), and auto-discovery uses 1 card |

(`tools/evaluate_msdwild.py`, `bench/msdwild_ko_summary.txt`)

| Method | Share found | Other people among what was included (overall) | Per-person median |
|---|---|---|---|
| Reference recording | 81% | 25.3% | 8.4% (16 of 27 people under 10%) |
| Auto-discovery (1 card) | 80% | 15.1% | 7.1% (17 of 26 people under 10%) |

More is found than in real meetings, but more of other people is mixed in. Most of the wrongly included time falls in stretches that the ground truth assigns to other speakers (unmarked stretches account for 0.2 minutes),
and it is concentrated in a few videos. In the largest video eight people spoke but only three voice clusters appeared, so two similar-sounding people became one cluster and each included more than
30 seconds of the other's speech. Two very similar voices within one recording cannot be separated by the current method. Choosing strictly reduces it (auto-discovery "strict" 64% / 9.7%) but
also reduces the amount found. Turning off cluster merging (38.6% / 33.7%) or treating even small clusters under 4 seconds as competitors (29.9% / 25.7%) made things worse, so neither was adopted.
For the two people mixed only in the reference method, the reference recording cut from their ground-truth "solo" stretch may contain other sounds.

A method was also measured that splits a cluster in two and splits it if the two halves are less similar. Even for the clusters that were heavily mixed, the two halves' similarity was
0.84-0.87, which is close to the same voice for the current speaker-fingerprint model. Only small clusters get split (2 of 6 Korean ones were actually mixed), and on real meetings
it split clean clusters, so it was not adopted. The commercial ECAPA Korean model mixes less (other people 17.3% / 9.1%) but finds only about half (44% / 43%,
`bench/msdwild_ecapa_ko_summary.txt`). This problem appears to be one of the model's power to separate similar voices rather than of the clustering method, and it is likely to improve only
with retraining on more Korean speakers.

The sample is small (17 videos, about 9 minutes of target speech). YouTube videos differ in conditions from family recordings, and recordings of one person over many days could not be tested.

## What it cannot do yet and what has not been confirmed

- **Real Korean family recordings**: real Korean recordings were measured on 27 people from YouTube videos (MSDWild) (share found 80%, per-person median of other people 7-8%; see "Validation on real Korean video" above). Recordings spanning many days were measured only on English meetings. Voice change over several years, different phones, and performance on Korean family conversation are not yet known. A tool that measures them once recordings are marked (`tools/evaluate_real.py`) is ready. A few thresholds (one step stricter, "clearly the same person" at 0.76) were chosen by looking at the synthetic test sets.
- **Many voice clusters in long recordings**: in real recordings of several hours one person is split into dozens of clusters. Choosing one card makes the app follow clusters of the same person, but the card list is long (see "Validation on real recordings" above).
- **Two very similar voices in one recording**: if they merge into one cluster, each includes the other's speech (more than 30 seconds in one real Korean video).
- **Two people speaking at once**: a segment is included only when a person presses "Yes" in the confirmation list. When the target speaks 5 dB quieter with room reverberation, even target speaker extraction recovers only 34%.
- **Noisy restaurants (0 dB)**: 75-82% is found on the condition set. A reverberation-removal step (WPE) had little effect and was not adopted (`bench/condition_sv_wpe.txt`).
- **License**: the most accurate default model is non-commercial. The commercial ECAPA Korean model is similar on the condition set but less accurate on the speaker-separation test,
  and choosing a voice cluster mixed with another person in auto-discovery can include that person's voice (1 trap in the overlapping-speech set, 2.0 s).
- **Privacy**: voice can count as biometric information. The consent process for handling another person's voice, such as a parent's, has to be designed at the product stage.

## Structure

```
app.py                 interface (Streamlit)
visual.py              waveform figures for the interface (gray = other people, green = target) and styles
cli.py                 command line
vm/audio.py            decoding, date estimation, phone-quality detection and conversion
vm/engine.py           speech detection (Silero VAD), speaker-fingerprint model list and thresholds, device selection (cuda -> mps -> cpu)
vm/samresnet.py        SimAM-ResNet34 model definition (ported from WeSpeaker)
vm/augment.py          adds reverberation, noise, compression and phone quality for condition fingerprints
vm/library.py          folder scan (multiple workers) and cache
vm/speakers.py         auto-discovery, reference registration, competitor comparison, two-stage search, overlapping segments, applying human confirmation
vm/tse.py              target speaker extraction (TD-SpeakerBeam, ported from ESPnet)
vm/timeline.py         grouping by year, Voice of the Year, segment list
vm/transcribe.py       transcription (faster-whisper, optional)
web/service.py         online service: sessions, piecewise upload, job queue, cleanup, content for the interface
web/server.py          online service API (FastAPI), security headers, rate limit on session creation
web/static/            online service interface (HTML, CSS, JavaScript, subset fonts)
Dockerfile, deploy/    container and deployment settings for the online service
tests/                 automated tests (pytest)
tools/                 building test sets, evaluation, model comparison, threshold conversion, Korean fine-tuning, data download, screen capture
bench/                 ground-truth files and measurement records (bench/server/ was measured on the GPU server)
```

Implementation notes
- The scan cache is written to a temporary file and then swapped in, and if reading fails it is deleted and recomputed. This avoids a folder that can never be read again because the machine stopped mid-write and left an empty file.
- Even the strict levels take candidates as generously as the default level. Raising the candidate threshold as well shifts the 2 s chunk boundaries, so a stricter setting could include more of a similar relative.
- When the confirmation list drops a segment because it "overlaps an included segment", only those overlapping by more than half are dropped. Overlapping speech tends to sit right next to included segments.
- The segments to listen to for each voice are chosen within 8 seconds either side of the representative piece. Searching the whole file as before, splitting voices in a recording of several hours never finished.
- Streamlit runs the interface file as `__main__`, so `__main__` is replaced by an empty module only while the scan-worker process (spawn) starts. If a worker dies, the remaining files are computed in this process.
- On torch 2.12 CPU, extracting ECAPA fingerprints in batches of 16 or more is over 100 times slower, so CPU is fixed to a batch of 8. SpeechBrain 1.1 fails when loaded straight onto the Mac GPU, so it is loaded on the CPU and then moved.
- Importing the whole WeSpeaker package pulls in modules that do not match the current torchaudio, so only the model definition was ported (output difference at most 0.0000006 from the original).
- Scan workers must restrict math-library threads to one so that they do not take cores from each other.
- The interface fonts (Gowun Batang, Pretendard) are fetched from a CDN when the internet is available. Only the fonts are fetched; no recordings or analysis results are sent.

## License

The code is MIT-licensed ([LICENSE](LICENSE)). `vm/tse.py` (ESPnet) and `vm/samresnet.py` (WeSpeaker), ported from other projects, follow
their original terms, Apache-2.0. Model weights and data are not in the repository and follow their own terms. The default speaker-fingerprint model can be used only non-commercially.

## Sources

The code, models and data used, with their licenses, are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Data is downloaded from the original sources by `tools/fetch_data.py` and is not in the repository.
