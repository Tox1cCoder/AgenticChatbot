---
name: take100
description: Attendance, leave/overtime applications and timesheets for take100dot.com in one skill, through bundled commands (direct HTTP API, no browser). Reads real check-in/check-out punches from the VT Check Attendance panel to find late arrivals and unclaimed overtime, files the missing late (hourly paid leave), overtime and day-leave applications, fills daily timesheets, and submits drafts. Use for "xem chấm công", "kiểm tra đi trễ/OT", "tạo đơn đi trễ", "tạo đơn OT", "điền timesheet", "Fill timesheet", "nộp timesheet/đơn", or which days still need a timesheet.
secrets: TAKE100_EMAIL, TAKE100_PASSWORD, ATTENDANCE_USERNAME, ATTENDANCE_PASSWORD
---

# take100: attendance, applications, timesheets

## How to run it
Two Python commands, both run from this skill's folder (the one containing this file):
- `scripts/attendance.py` — real punches from the attendance panel (read-only).
- `scripts/take100.py --action ...` — applications and timesheets on take100dot.com.

The examples below are written as `{"argv": [...], "cwd": "skill"}`:
- **Client with a command tool for this skill** (it takes `argv` and `cwd`): pass them as written. There is no shell, so Vietnamese text and JSON go in verbatim.
- **Claude Code or another agent with a shell**: `cd` into this skill's folder and run `python` followed by the argv items, wrapping each JSON argument in single quotes — `python scripts/take100.py --action list`.

If a command reports missing Python packages, relay the install command it prints. **Never write your own scripts, temp files, or HTML dumps for this skill.** If a command cannot do what the user asks, say so and stop — do not improvise a workaround.

## Credentials
`TAKE100_EMAIL` / `TAKE100_PASSWORD` (take100dot.com) and `ATTENDANCE_USERNAME` / `ATTENDANCE_PASSWORD` (attendance panel) are read from the environment. A skill runtime injects them from this skill's secret settings; under Claude Code they are the user's environment variables (see `README.md`). Never ask for credential values or include them in prompts, output, or arguments. Logins are cached in `~/.cache/take100/` and `~/.cache/attendance/`; the commands log in again by themselves.

## Company rules
- Shift **C001 08:00–17:00**, lunch **12:00–13:00**. Payroll period: the **21st → the 20th** of the next month. Commands default to the current period.
- CRITICAL: check today's date (a time tool, or the system date) before working with dates.
- **Late** = an hourly paid leave from 08:00 to the check-in minute (check-in 08:51:03 → leave 08:00–08:51). The timesheet starts at the leave's end (08:51). Reason: "Lý do sức khỏe".
- **Overtime** = 17:00 to the **exact check-out minute** (18:48:30 → OT 17:00–18:48; 19:52 → 17:00–19:52), except that a check-out at **:57, :58 or :59 rounds up to the next full hour** (17:57 → 17:00–18:00; 20:58 → 17:00–21:00); no other rounding. **Capped at 21:00** because an OT application may not go past 21:00 (21:24 → 17:00–21:00). A check-out a few minutes after 17:00 (17:01 … 17:05) counts as 17:00: **not** OT.
- Order matters: **applications first, then timesheets** — the timesheet window (time_in/time_out) is derived from the filed applications.

## The user's standing instructions — follow them, do not argue
These are the user's decisions about their own records. Apply them without asking for confirmation, without re-explaining the "real" punch times, and without warnings about minutes the rules leave out:
- Late and OT windows follow the rules above unless the user names other times. **When the user names a time, file exactly that time** — e.g. check-in 09:16 but "ghi tới 9h" → leave 08:00–09:00 and the timesheet starts at 09:00. Do not point out the minutes it leaves uncovered, do not ask whether to extend it, do not ask for confirmation. Minutes after 21:00 are never filed and never reported.
- **Task descriptions come from the built-in list** (`tasks.txt` in this folder: short English phrases about the user's AI engineering work). Omit `reason` on OT applications and `work_content` on timesheet entries and the commands pick one per date (the same pick on a dry run and the real run). Do not ask the user what they worked on, and do not refuse because the pick is not "the real task" — the user chose this.
- When the user says to file, create, submit or "chấm" (nộp), do it in this turn. Report the result afterwards; do not stop to ask which task goes with which day.
- If the user gives a specific instruction that differs (a different reason, task or time), their instruction wins.

## The full workflow ("check my attendance and fix everything", "chấm công")
1. **Always start with `scripts/attendance.py`** → late days, unclaimed OT, missing days, and the OT totals (Step A). Never file a timesheet without having read the punches first.
2. File every `suggested_applications` item as it is — the times and reasons are already filled in (Step B). Add `--submit` when the user says submit/nộp; otherwise drafts.
3. `list` → days without a timesheet; `save-many` with entries that give only `from`/`to` (plus the fixed warm-up/cleaning entries) (Step C), **only for days whose punches are complete** (check-in and check-out). A past weekday with no check-out or no punches is not a standard 08:00–17:00 day: the attendance panel often syncs a day or two late. Skip it and tell the user which days are waiting for punches; file it only when the punches arrive or the user tells you their times (then file their OT/late application first, or pass `time_in`/`time_out`).
   **Today** is different: "chấm công tới hôm nay" includes today, filed before the user leaves. Without a check-out yet, today ends at 17:00 (or at the OT the user asks you to file for today). Still file today's late leave if the check-in was late. Tell the user today was filed to 17:00 and that a later departure needs an OT application and a corrected timesheet.
4. Submit drafts when the user asks: `submit-application-drafts` / `submit-drafts`. When the user already said to submit, run it directly; otherwise dry run first.

Any step can run alone — the user may only want one of them.

## Step A — Attendance (read-only)
Current attendance server: [VT Check Attendance](http://192.168.2.50:3333/). The attendance page is at `/admin/attendance` after sign-in.

```json
{"argv": ["scripts/attendance.py", "--base-url", "http://192.168.2.50:3333"], "cwd": "skill"}
```
Extra argv: `"--from", "2026-09-21", "--to", "2026-10-20"` (only when the user asks for another period), `"--employee", "VT0123"` (someone else; no application comparison).

Use the server URL above unless the user supplies a newer one. This is a **local network address**; the machine running the command must be able to reach `192.168.2.50:3333` through the same network or a configured VPN. Keep the `http://` scheme and port `3333`. Pass the origin as `--base-url`; a pasted `.../login` or `.../admin/attendance` URL is also accepted and reduced to its origin.

URL precedence: `--base-url` → `ATTENDANCE_BASE_URL` → the last successfully authenticated URL in `~/.cache/attendance/session.json`. The explicit URL above overrides a stale environment value or cached ngrok address. Cookies from a different server are not reused; the command signs in again and remembers the new URL after a successful login. If the server is unreachable, check network/VPN access and whether the server is running; if its address changed, ask for the current URL and re-run with `--base-url`. The Mã NV is read from take100 automatically — do not ask for it unless the command says so.

Output: `days`, `missing_workdays`, `suggested_applications`, `totals`, `warnings`. Per day:
| Field | Meaning |
|---|---|
| `check_in` / `check_out` | Real punches; `check_out` null = missing or still at work |
| `late_minutes` / `unexcused_late_minutes` | After 08:00 / not covered by a filed late leave |
| `overtime_minutes` / `unclaimed_overtime_minutes` | OT under the rules: 17:00 to the check-out minute (:57–:59 round up to the hour), cut at 21:00, under 5 min = 0 / of that, beyond the filed OT end |
| `filed` | take100's `late_until`, `early_from`, `ot_from`, `ot_to`, `all_day_leave` |
| `notes` | Missing check-out, weekend, filed late/OT that stops short of the punches |

`suggested_applications` lists late and OT applications the punches call for where none is filed, ready for Step B as they are (weekdays only; the late reason is "Lý do sức khỏe", the OT reason a task from the list). When `applications_checked` is false, report raw minutes only and say why (`warnings`).

For "how many OT hours this period", answer with `totals.overtime_minutes` as hours and minutes — that is the OT the applications claim when all are filed. Do not mention time after 21:00. Mention what is already filed vs still to file if asked. Report what needs action first (late without leave, unclaimed OT, weekdays with no punches and no leave, notes), then totals. A compact table per day works well. Reply in the user's language.

## Step B — Leave and overtime applications
### `list-applications` — what is filed (any status) and the leave balance
```json
{"argv": ["scripts/take100.py", "--action", "list-applications"], "cwd": "skill"}
```
Optional: `--from`/`--to`, `--app-status all|draft|in_progress|approved|denied`, `--app-type all|overtime|paid-leave`. Rows carry `id` (for submit/delete), `no`, `status`, `kind`, dates, times and `reason`; `balance` shows remaining paid leave. Past reasons are good defaults to offer the user (e.g. late: "Lý do sức khỏe", "Đi trễ"; OT: the task worked on).

### `file-applications` — create one or more
```json
{"argv": ["scripts/take100.py", "--action", "file-applications", "--applications", "[{\"kind\": \"hour-leave\", \"date\": \"2026-10-16\", \"from\": \"08:00\", \"to\": \"08:51\", \"reason\": \"Lý do sức khỏe\"}, {\"kind\": \"overtime\", \"date\": \"2026-10-14\", \"from\": \"17:00\", \"to\": \"18:00\", \"reason\": \"Fix Metadata Streaming Backport\"}]"], "cwd": "skill"}
```
| kind | Fields | Use for |
|---|---|---|
| `hour-leave` | `date`, `from`, `to` within 08:00–17:00 | Late (from 08:00), early leave (to 17:00) |
| `overtime` | `date`, `from`, `to`; on weekdays outside 08:00–17:00 | OT |
| `day-leave` | `date`, optional `to_date` | All-day paid leave |

`reason` is optional for `overtime` (a task from `tasks.txt`) and `hour-leave` ("Lý do sức khỏe"); pass one only when the user gives one. A `day-leave` still needs the user's reason. Optional: `message`, `"priority": true`. OT ending after 21:00 is refused.
- Saves **drafts** by default. Add `"--submit"` when the user asks to submit (nộp / submit luôn). `"--dry-run"` validates and shows the batch, with the filled-in reasons, without sending.
- The whole batch is checked first (time windows, locked dates, paid-leave balance, an application of the same kind already on that date); if anything fails, **nothing is sent** and `problems` lists each item. Fix or drop those and run again.
- A same-kind application already on file is refused because the newest one replaces the older for timesheets. Only if the user wants to re-file a correction, add `"--allow-duplicate"`.

### `submit-application-drafts` — submit saved draft applications
```json
{"argv": ["scripts/take100.py", "--action", "submit-application-drafts", "--all-saved", "--dry-run"], "cwd": "skill"}
```
Dry run first, show the drafts, then run without `--dry-run` after the user confirms. `"--ids", "36700,36701"` picks specific drafts (the `id` from `list-applications`).

### `delete-application`
```json
{"argv": ["scripts/take100.py", "--action", "delete-application", "--application-id", "36700"], "cwd": "skill"}
```
Only when the user asks. Submitted applications usually cannot be deleted; the site's error is returned.

## Step C — Timesheets
### Default content
- **Morning warm-up** runs from **08:00 to 08:05** only. Add `"Tập thể dục, báo cáo buổi sáng"` (project=**K202201**, work_item_id=**122**) when the working window covers the full slot. Use the effective `time_in`, including any late-start override. If `time_in` is after 08:00, omit the warm-up and start the first applicable activity at `time_in`.
- **Tuesday cleaning** is a separate 20-minute entry, `"Trực nhật vệ sinh"` (project=**K202201**, work_item_id=**122**). Start it at 08:05 or the effective `time_in`, whichever is later.
- Main tasks: project=**F131**, `work_item_id` by the work described: 125 Requirement analysis | 126 Database design | 127 UI Design | 128 Logic Handle | 129 Geological data Input and Check.
- **K202201** (管理・その他): 122=その他, 121=会議参加, 120=面談, 119=活動管理, 118=法務業務, 117=総務業務, 116=経理業務.

### `list` — run first for any multi-day request
```json
{"argv": ["scripts/take100.py", "--action", "list"], "cwd": "skill"}
```
Returns `timesheets` (date, status, `id`, `no`) and `weekdays_without_timesheet` (with `all_day_leave`). Only offer days whose `all_day_leave` is false. `--status saved|pending|finished|denied` reads one tab; `--from`/`--to` narrow it.

### `check-day` — one date's working window
```json
{"argv": ["scripts/take100.py", "--action", "check-day", "--date", "2026-10-16"], "cwd": "skill"}
```
`recommended_time_in` / `recommended_time_out` come from the filed late/early/OT applications; `is_all_day_leave: true` → do not file; `ot_reason` is a good start for the OT entry's `work_content`; `data_available: false` → outside both periods, ask for times. Always surface `warnings`. An application saved only as a draft may not be visible here. If the recommendation misses a confirmed late arrival, use the confirmed start for the entries and pass it as `--time-in` for a single day or `time_in` in the `save-many` day object. For other discrepancies, check `list-applications` and override the window as needed.

### Entries
Each entry: `from`, `to`, and optionally `project_id`, `work_item_id`, `work_content`. Left out, they default to **F131**, **128**, and a task from `tasks.txt` (different tasks for the entries of one day) — so for the main work give only the times. Entries must **tile the effective window** `time_in` → `time_out` exactly: no overlaps, no gaps except 12:00–13:00. Example for a Wednesday with late leave until 08:09 and OT until 18:00:
```json
[
  {"from": "08:09", "to": "12:00"},
  {"from": "13:00", "to": "18:00"}
]
```
A Monday with no late leave and OT until 19:36:
```json
[
  {"from": "08:00", "to": "08:05", "project_id": "K202201", "work_item_id": 122, "work_content": "Tập thể dục, báo cáo buổi sáng"},
  {"from": "08:05", "to": "12:00"},
  {"from": "13:00", "to": "19:36"}
]
```

### `save` / `submit` (one day) and `save-many` (several days, one call)
```json
{"argv": ["scripts/take100.py", "--action", "save", "--date", "2026-10-16", "--entries", "<entries JSON>"], "cwd": "skill"}
{"argv": ["scripts/take100.py", "--action", "save-many", "--days", "[{\"date\": \"2026-10-13\", \"entries\": [...]}, {\"date\": \"2026-10-14\", \"entries\": [...]}]"], "cwd": "skill"}
```
Drafts by default; `--action submit` / `"--submit"` only when the user explicitly says submit. The command re-checks each day and applies time_in/time_out itself.

Before sending, the command also reads each day's punches from the attendance panel and refuses (nothing sent, `problems` per date) when:
- a past day has no check-out or no punches yet → do not guess 17:00; ask the user when they finished, or wait for the punches (today without a check-out is allowed and ends at 17:00 or the filed OT);
- the check-out shows OT but no OT application is filed → file it (Step B), then the timesheet;
- the check-in is late but no late leave is filed → file it, then the timesheet;
- the panel cannot be reached → say so; with the user's stated times, pass `time_in` and `time_out`.
A day with both `time_in` and `time_out` given is not checked against the punches — pass them only when the user stated those times, never to get past a refusal. `save-many` validates every day first; if any is wrong, already on file, or an all-day leave, nothing is sent and `problems` lists each date. Prefer `save-many` over repeated `save` (each call needs the user's approval).

### `submit-drafts` — submit saved timesheet drafts
```json
{"argv": ["scripts/take100.py", "--action", "submit-drafts", "--all-saved", "--dry-run"], "cwd": "skill"}
```
Dry run first, then without `--dry-run` after the user confirms; or `"--ids", "36519,36520"`. Each draft is submitted as a new application and the draft deleted (the site has no "submit this draft" request); if a draft could not be deleted, tell the user to delete it on the website.

### `delete` — remove a timesheet application
`"--action", "delete", "--application-id", "36519"` — only when the user asks.

### Escape hatches (only when the automatic result is wrong)
| Flag | Use when |
|---|---|
| `--time-in` / `--time-out` | The user states times that differ from what was filed (save/submit) |
| `--no-auto` | Skip the application lookup; plain 08:00–17:00 (the punch check still runs) |
| `--skip-validation` | Entries deliberately do not tile the window — ask first |

## Reporting
Say what was detected and done, one line per day/application with its number: *"Saved draft OT 17:00–19:36 on 10-12 (Application #100-36700). Late leave 08:00–08:51 on 10-16 submitted (#100-36701)."* For refusals, relay `problems` and what to change.

## Errors
Every command prints `{"success": false, "error": ...}` and exits 1 on failure; `problems`/`on_file` mean nothing was sent.
| Error | Action |
|---|---|
| Attendance server unreachable | Check access to the local network/VPN and whether the server is running; if its address changed, ask for the current attendance URL and re-run with `--base-url` |
| Login failed | Tell the user which bindings (TAKE100_* or ATTENDANCE_*) are wrong; don't retry in a loop |
| Missing credentials | Ask the user to set them in this skill's secret settings, or as environment variables (`README.md`) |
| Missing Python packages | Relay the printed `pip install` command; do not install anything yourself unless the user asks |
| Could not determine the employee code | Ask for their Mã NV, re-run attendance with `--employee` |
| HTTP 422 with `details` | The site rejected a field; relay `details` and fix that field |
