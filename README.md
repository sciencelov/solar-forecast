<h1 align="center">MorgenBriefing</h1>

<p align="center">
  A personal daily dashboard for Android.
</p>

<p align="center">
  <img src="docs/screenshot-dashboard.png" alt="MorgenBriefing dashboard" width="300">
</p>

---

## Overview

MorgenBriefing brings the information you check every morning onto a single
screen: weather, calendar, email, commute, shopping list, medication
reminders, and a journal. Each topic is a tile. Tapping a tile expands it
into a full detail view.

The app is built with Kotlin and Jetpack Compose. Module data is stored
locally on the device.

## Features

| Tile | Description |
|---|---|
| **Weather** | Current temperature, daily high and low, conditions, and chance of precipitation, from the Open-Meteo REST API |
| **Calendar** | Today's agenda from the device calendar, including all-day events and locations |
| **Email** | Unread count and message summaries from an IMAP account |
| **Commute** | Saved routes, opened in Google Maps for live traffic |
| **Medication** | Daily reminders with exact alarms, restored after a reboot or time change |
| **Shopping list** | Checklist with active, completed, and inactive items |
| **Journal** | Daily entries with a mood indicator |

## Technical Design

### Architecture

The app follows MVVM with unidirectional data flow. ViewModels expose UI
state, Jetpack Compose renders it, and user actions flow back to the
corresponding ViewModel.

### Persistence

Lists are stored as JSON files through `AtomicJsonStore`. Writes are
serialized with a coroutine `Mutex` and go through a temporary file, so an
interrupted write does not damage the existing data. If a file is corrupted,
it is backed up before the store falls back to its defaults.

### Alarms

Medication reminders use `AlarmManager.setExactAndAllowWhileIdle` when the
exact-alarm permission is granted. Broadcast receivers reschedule active
reminders after a reboot, a time change, or a permission change.

### Calendar

Today's events are read from `CalendarContract.Instances`. All-day events
need separate handling because Android stores them in UTC.

### Networking

Weather data is requested from Open-Meteo with `HttpURLConnection` on
`Dispatchers.IO`, off the main thread.

A file-by-file reference is available in [CODEBASE.md](CODEBASE.md).

## Tech Stack

| | |
|---|---|
| **Language** | Kotlin |
| **UI** | Jetpack Compose, Material 3 |
| **Min SDK** | 26 (Android 8.0) |
| **Compile SDK** | 37 |
| **Build** | Gradle |

## Getting Started

**Requirements:** Android Studio Ladybug (2024.2) or newer, and JDK 17 or
later.

```bash
git clone https://github.com/sciencelov/MorgenBriefing.git
cd MorgenBriefing
./gradlew :app:assembleDebug
```

## Optional: Daily Email Briefing

The repository includes a Google Apps Script that sends an HTML briefing
with weather and calendar to your Gmail at 7:00 every morning.

1. Create a new project at [script.google.com](https://script.google.com/).
2. Paste in the contents of
   [`scripts/MorgenBriefingScript.gs`](scripts/MorgenBriefingScript.gs).
3. Set `LAT` and `LON` at the top of the file.
4. Run `setupDailyTrigger` and grant the requested permissions.

## License

Released under the [MIT License](LICENSE).
