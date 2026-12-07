# TegraNova AI Studio — Installation auf der Nintendo Switch

**Version:** 0.1.0 · **Ziel:** Nintendo Switch V1 (Erista, HAC-001), Atmosphère CFW, Horizon OS.

> **Wichtig — ehrlicher Status:** Beide Programme (`TegraNova.nro`,
> `TegraNovaDiag.nro`) lassen sich mit devkitA64/libnx **nachvollziehbar
> cross-kompilieren** (nicht byte-identisch: Debug-Pfade stecken im NRO, siehe
> `PROJECT_STATE.md`). Sie wurden **noch nicht auf einer echten Konsole
> getestet** (kein Gerät verfügbar). Aussagen zur Laufzeit, zum Speicherbedarf
> und zur Inferenzgeschwindigkeit auf Hardware sind daher Erwartungen, keine
> Messungen. Die einzigen gemessenen Werte stammen vom Entwicklungs-PC
> (x86-64) und stehen in `BENCHMARKS.md`.

## 1. Voraussetzungen

- Nintendo Switch V1 mit funktionierendem **Atmosphère** (hbmenu erreichbar).
- microSD-Karte, die die Konsole bereits nutzt (FAT32 oder exFAT).
- Ein Kartenleser oder USB-Massenspeicher-Zugriff auf die SD-Karte.
- Kein zusätzliches CFW-Modul, kein Bootloader-Eingriff, keine Formatierung.

TegraNova ändert **keine** Boot-Konfiguration, installiert keine Systemmodule
und schreibt ausschließlich unter `sdmc:/switch/TegraNova/`.

## 2. Paket entpacken

Das Release-ZIP heißt `TegraNova-Switch-v0.1.0.zip` und enthält bereits die
richtige Ordnerstruktur:

```
switch/TegraNova/TegraNova.nro
switch/TegraNova/TegraNovaDiag.nro
switch/TegraNova/config/
switch/TegraNova/models/llm/ ...
switch/TegraNova/logs/
...
```

Das ZIP **auf die Wurzel der SD-Karte** entpacken, sodass der Ordner
`switch/TegraNova/` neben dem bereits vorhandenen `switch/`-Ordner liegt.
Vorhandene Dateien anderer Homebrew werden nicht überschrieben, solange sie
nicht denselben Pfad haben.

Prüfsumme (auf dem PC, im `dist/`-Ordner neben dem ZIP):

```bash
cd dist && sha256sum -c SHA256SUMS        # Linux / macOS / Git Bash
certutil -hashfile switch\TegraNova.nro SHA256   # Windows (cmd)
```

## 3. Starten

1. Konsole starten, Atmosphère wie gewohnt booten.
2. hbmenu öffnen (Album-Taste oder Titel-Override, je nach Setup).
3. `switch/TegraNova/TegraNova.nro` starten.

Alternativ per Netzwerk (nxlink, nur für Entwicklung):

```bash
nxlink -s switch/TegraNova/TegraNova.nro
```

Beim Start prüft die App den vorhandenen Heap, scannt `models/llm/` nach
`.gguf`-Dateien und legt fehlende Ordner an. Ist kein Modell vorhanden, bleibt
die Oberfläche bedienbar; im Chat steht dann ein Hinweis statt einer Antwort.

### Bedienung (Controller)

| Taste | Funktion |
|---|---|
| Steuerkreuz | Navigation (Sidebar und Inhalte) |
| A | Bestätigen / Modell laden bzw. entladen |
| B | Zurück / laufende Generierung abbrechen |
| X | Im Chat: System-Tastatur für die Eingabe öffnen |
| Y | Kurzer Messlauf (32 Tokens, greedy) auf dem geladenen Modell |
| − | Simple Mode / Expert Mode umschalten |
| + | Anwendung beenden |
| Touch | Direkte Auswahl von Sidebar und Listen |

## 4. Modelle ablegen

Modelle im GGUF-Format gehören nach:

```
sdmc:/switch/TegraNova/models/llm/<name>.gguf
```

Empfohlen für 4 GB RAM: SmolLM2 135M/360M, Qwen2.5 0.5B, Qwen3 0.6B, danach
TinyLlama 1.1B oder Llama 3.2 1B. Details und Bezugsquellen:
`docs/MODEL_DOWNLOAD_DE.md`.

Die App lädt Modelle ausschließlich aus diesem Ordner. Unterordner werden
nicht rekursiv durchsucht.

## 5. Wo Dateien landen

Alles liegt unter `sdmc:/switch/TegraNova/`:

| Pfad | Inhalt |
|---|---|
| `config/settings.json` | Einstellungen (Sprache, Theme, Threads, Kontext, API) |
| `config/credentials.json` | optionale HF-/Civitai-Tokens (Klartext, siehe `SECURITY.md`) |
| `logs/tegranova.log` | strukturiertes Laufzeitprotokoll, Token werden redigiert |
| `chats/session.json` | letzte Chat-Sitzung |
| `benchmarks/latest.json` | letzter Benchmark-Lauf |
| `diagnostics/report.json` | Hardware-/Plattformbericht (Diagnose-NRO) |
| `outputs/images/`, `outputs/videos/`, `outputs/frames/` | Ausgaben (Bild/Video noch nicht implementiert) |
| `downloads/` | Download-Queue und temporäre Dateien |
| `cache/` | temporäre Dateien |

Einstellungen und Modelle überleben ein App-Update, weil das NRO sie nie
überschreibt. Kritische Metadaten werden atomar geschrieben (temporäre Datei,
dann Umbenennen).

## 6. Lokale API (optional, standardmäßig aus)

Der HTTP-Dienst ist **standardmäßig deaktiviert**. Er ist im gemeinsamen Kern
implementiert und wird aktuell vom **Desktop-Begleiter** gestartet, nicht vom
Switch-NRO (dieser zeigt den Status nur an):

```bash
# auf dem PC, Modell optional
tegranova serve -m pfad/zu/modell.gguf
# → http://127.0.0.1:11434, keine Authentifizierung auf Loopback
```

- Standardbindung: `127.0.0.1` (nur lokal), **ohne** Token-Prüfung.
- LAN-Zugriff nur mit `--lan`; dabei ist ein Token **immer** Pflicht. Ist keins
  angegeben (`--token`), erzeugt der Server eins und gibt es einmal aus.
- `--lan --no-token` wird mit einer Fehlermeldung abgelehnt.
- Ein NRO kann nach dem Beenden **nicht** im Hintergrund weiterlaufen —
  Horizon beendet den Prozess. Es gibt keinen Dienst, der ohne die App läuft.

Unterstützte Endpunkte: `/api/version`, `/api/tags`, `/api/ps`, `/api/show`,
`/api/generate`, `/api/chat`, `/api/pull`, `/api/delete`, `/v1/models`,
`/v1/chat/completions` (SSE). `/v1/images/generations` antwortet bewusst mit
`501 Not Implemented`, solange keine Diffusion-Inferenz existiert.

## 7. Diagnose-NRO (M0)

`TegraNovaDiag.nro` starten. Das Programm zeigt den Bericht im Konsolenfenster
und schreibt `sdmc:/switch/TegraNova/diagnostics/report.json`.

Der Bericht kennzeichnet jede Zeile mit ihrer Quelle:

- `measured` — zur Laufzeit ausgelesen (z. B. Heap über `svcGetInfo`),
- `documented` — aus öffentlicher Dokumentation (z. B. A57-Kerne),
- `assumed` — plausible Annahme, nicht geprüft,
- `unavailable` — auf Retail-Horizon nicht lesbar (z. B. Temperatur, Takt).

Auslesen am PC: JSON mit einem Editor öffnen oder

```bash
py -3 -m json.tool diagnostics/report.json
```

Wichtig: Der Diagnose-Bericht ist die Grundlage für jede spätere
Kompatibilitätsaussage. Ohne ihn bleibt ein Modell „expected compatible“,
nicht „verified“.

## 8. Deinstallation

1. `sdmc:/switch/TegraNova/` löschen (NROs, Modelle, Logs, Ausgaben).
2. Fertig. Es wurden keine Systemtitel, Boot-Dateien oder anderen
   SD-Bereiche verändert.

Modelle können vorher gesichert werden; sie sind reine Datendateien.

## 9. Was dieses Release nicht kann

- Keine GPU-Beschleunigung. Maxwell-CUDA ist unter Horizon nicht verfügbar;
  Vulkan/deko3d-Backends sind als `NotImplemented` registriert und werden nie
  automatisch ausgewählt.
- Keine Bild-/Videogenerierung (Diffusion ist Forschung, kein Codepfad).
- Keine Garantie für Modelle > ~1,5 B Parameter; der Speicherbedarf wird vor
  dem Laden geschätzt, nicht garantiert eingehalten.
- Kein Hintergrundbetrieb, kein Autostart, kein Forwarder.
