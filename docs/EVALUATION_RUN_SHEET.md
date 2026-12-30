# SecurePass evaluation run sheet (about 20 volunteers)

Everything below runs from the `SecurePass` folder with the project Python:
`.\.venv\Scripts\python.exe <script>` (shortened to `py` here). No photo or video is ever
saved by these scripts. Probes are stored as embeddings and trials as one CSV row each, in
`results/` (git-ignored). Delete `results/` and the volunteers' enrolment afterwards if
they ask.

## 0. Before the volunteers arrive

1. Close Zoom, Teams and the Camera app. Use one room and one lighting setup; note them.
2. Attack media, made only from volunteers who agree (consent form, item 4):
   - print: one colour A4/A5 photo each of 10 volunteers;
   - phone photo: a clear photo of the same 10 on a phone;
   - video replay: a 10-second video of each turning their head left and right.
3. Back up the current enrolment: copy `data/embeddings.json` to a safe place.
4. Split the group: **16 enrolled** volunteers and **4 not enrolled** (U01–U04).

## 1. Every enrolled volunteer (about 4 minutes each)

| Step | Command | Notes |
|---|---|---|
| Consent | form signed | keep the paper copy |
| Enrol | `py enroll.py --id <ROLL> --name "<NAME>"` | 5 samples, small head turns between them |
| Step away | – | stand up, come back: probes must not be copies of the enrolment |
| Probes | `py evaluate.py probe --subject <ROLL> --count 10` | look around a little while it captures |
| Live trials | `py evaluate.py trial --subject <ROLL> --scenario live --trials 3` | complete the 3 random tasks (4-dir arrows + blink) |

## 2. Every non-enrolled volunteer (about 1 minute each)

| Step | Command |
|---|---|
| Consent | form signed |
| Probes | `py evaluate.py probe --subject U01 --count 10` (U02, U03, U04 ...) |
| Unknown trials | `py evaluate.py trial --subject U01 --scenario live --trials 2` |

## 3. Attacks (10 volunteers whose media you made)

For each of those 10, two attempts per attack type, which gives 20 trials per type:

```
py evaluate.py trial --subject <ROLL> --scenario print_photo  --trials 2
py evaluate.py trial --subject <ROLL> --scenario phone_photo  --trials 2
py evaluate.py trial --subject <ROLL> --scenario video_replay --trials 2
```

Present the medium honestly: hold it still for print and phone photo; for the video,
start it playing and keep the phone steady. Do not try to "help" the attack or make it
fail. MiniFASNet scores are logged automatically in the same trials, so the passive
model is compared with the 6-layer active defence on exactly the same attempts.

## 4. Attendance-logic checks (5 minutes, one enrolled volunteer)

```
py session.py open --course TEST-1
py attendance.py            # volunteer passes -> "Attendance marked"
                            # same volunteer again -> "already marked in this session"
py session.py close
py attendance.py            # refuses to start: no session open
py session.py open --course TEST-2
py attendance.py            # same volunteer is marked again (new session)
py session.py close
py export_attendance.py --session <ID>
```

Then open `py -m streamlit run dashboard.py`, take screenshots of the "By session"
and "Security events" tabs. Take these screenshots too: enrolment window, a live trial
mid-challenge, a print attack being rejected, and the "already marked" banner.

## 5. Timing and report

```
py evaluate.py bench --frames 300     # one volunteer sits in front of the camera
py evaluate.py report                 # writes results/metrics.json and results/summary.md
```

## Target counts

| Item | Count |
|---|---|
| Enrolled identities | 16 (plus the two team members if enrolled) |
| Genuine probe embeddings | 160 |
| Impostor comparisons | about 160 × 15 + 40 × 16 ≈ 3,000 |
| Live attendance trials | 48 |
| Unknown-person trials | 8 |
| Print / phone photo / video replay trials | 20 each |
