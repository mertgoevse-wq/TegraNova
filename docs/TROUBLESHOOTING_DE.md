# TegraNova AI Studio — Fehlerbehebung

Gilt für `TegraNova.nro` und `TegraNovaDiag.nro`, Version 0.1.0.
Status: cross-kompiliert, **nicht auf Hardware verifiziert**. Die folgenden
Hinweise sind teils aus libnx-/Horizon-Dokumentation abgeleitet und als solche
gekennzeichnet.

## Das NRO erscheint nicht in hbmenu

- Pfad prüfen: Die Datei muss unter `sdmc:/switch/` liegen, z. B.
  `sdmc:/switch/TegraNova/TegraNova.nro`. hbmenu durchsucht `switch/`
  rekursiv; ein Ordner außerhalb wird nicht gefunden.
- Dateiendung muss `.nro` sein (nicht `.nro.zip`, nicht `.nsp`).
- ZIP vollständig entpackt? Manche Entpacker legen einen zusätzlichen
  Unterordner an (`TegraNova-Switch-v0.1.0/switch/...`) — dann liegt der Pfad
  eine Ebene zu tief.
- SD-Karte sauber ausgeworfen und neu eingelegt; hbmenu neu starten
  (Album verlassen und erneut öffnen).
- Bei Titel-Override-Setups: Der gewählte Titel muss weiterhin auf die
  hbmenu-/Homebrew-Weiterleitung zeigen.

## Schwarzer Bildschirm oder sofortiger Absturz

- **Applet-Modus vs. Anwendungsmodus:** Im Album-Applet stehen deutlich
  weniger Speicher und meist nur 3 CPU-Kerne zur Verfügung. Für Modelle
  > ~100 MB den Titel-Override (Vollanwendung) verwenden. Das ist eine
  dokumentierte Horizon-Einschränkung, kein TegraNova-Fehler.
- Prüfen, ob die Datei vollständig kopiert wurde: Größe gegen `SHA256SUMS`
  vergleichen.
- `logs/tegranova.log` auf der SD-Karte ansehen. Die letzte Zeile vor dem
  Absturz nennt meist den Schritt (Framebuffer, Font, Modell-Scan, Laden).
- Wenn die Schrift nicht geladen werden kann, fällt die App auf ein
  Textkonsolen-Fenster zurück („font error“). Das deutet auf eine beschädigte
  NRO hin — neu kopieren.

## „Out of memory“ / Modell lädt nicht

- Der verbleibende Heap wird beim Start gemessen und im Dashboard angezeigt.
  Ein Modell braucht: Gewichte + KV-Cache + Scratch + UI-Reserve. Die App
  schätzt vor dem Laden und verweigert zu große Modelle mit Begründung.
- Im Applet-Modus ist der Heap am kleinsten. Titel-Override verwenden.
- Kontextgröße reduzieren (Standard 1024). Der KV-Cache wächst linear mit dem
  Kontext; 2048 oder 4096 kosten bei kleinen Modellen schnell hunderte MB.
- Threads reduzieren gibt keinen Speicher frei, senkt aber den Druck auf den
  Scheduler. Speicher freigeben: Modell in der Modellliste entladen (A), dann
  ein kleineres laden.
- Sehr kleine Modelle (135M, Q4_K_M) zuerst testen, um die Plattform zu
  validieren.

## Modell zu groß / falsches Format

- Nur **GGUF** wird unterstützt. `.safetensors`, `.bin`, `.pt`, `.ggml` werden
  nicht geladen.
- Architekturen: llama, qwen2, qwen3 (validiert im Loader). Andere
  Architekturen werden mit klarer Meldung abgelehnt, statt falsche Ergebnisse
  zu liefern.
- Quantisierungen: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q6_K.
  Alles andere (z. B. Q2_K, IQ-Formate) wird abgelehnt.
- Parameterzahl und Dateigröße prüfen: `tegranova inspect modell.gguf` auf dem
  PC zeigt Architektur, Quantisierung, Tensoren und geschätzten Speicher.

## FAT32 und die 4-GiB-Grenze

- FAT32 kann **keine Datei ≥ 4 GiB** speichern. Große Modelle werden von den
  Anbietern in Shards (`model-00001-of-0000N.gguf`) geteilt.
- TegraNova führt Shards **nicht** zu einer Datei zusammen — das würde die
  Grenze nur verschieben und den Speicher sprengen. Jeder Shard wird einzeln
  gelistet und geprüft; ein Modell gilt erst als vollständig, wenn alle Teile
  vorhanden sind.
- Die SD-Karte **nicht** neu formatieren, nur um ein Modell zu laden. exFAT
  unterstützt große Dateien, erfordert aber eine Formatierung (Datenverlust)
  und wird von dieser Version nicht empfohlen.
- Faustregel: Modelle bis ~1 B Parameter in Q4_K_M bleiben unter 1 GiB und
  sind unkritisch.

## SD-Karten-Lesefehler / Abbrüche beim Laden

- Karte auf Fehler prüfen (`chkdsk` unter Windows, `fsck.vfat` unter Linux).
- Billige Karten brechen bei sequenziellen Reads ein. Die App liest gepuffert;
  bei wiederholten `EIO`-Fehlern Karte tauschen.
- Download-Dateien sind erst nach Größen- und SHA-256-Prüfung gültig
  (`.part` → Umbenennen). Eine übrig gebliebene `.part`-Datei ist ein
  unvollständiger Download und kann gelöscht werden.

## Lokale API nicht erreichbar

- Der Dienst ist **standardmäßig aus**. Auf der Konsole startet ihn dieses
  Release noch nicht; nutze den Desktop-Begleiter:
  `tegranova serve -m modell.gguf`.
- Adresse prüfen: standardmäßig `http://127.0.0.1:11434`. Port belegt? Mit
  `--port 11435` starten.
- Vom PC aus `curl http://127.0.0.1:11434/api/version` testen.
- Im LAN: `--lan` nötig, Firewall muss den Port erlauben, und die IP der
  Konsole/des PCs muss stimmen. `0.0.0.0` ist keine gültige Client-Adresse.

## „token required“ / 401

- Bei `--lan` ist ein Bearer-Token Pflicht. Der Server gibt ihn beim Start aus:
  `Authorization: Bearer <token>`.
- Eigenes Token setzen: `--token "<wert>"`. Token nicht in Logs oder Skripte
  schreiben; TegraNova redigiert bekannte Token-Muster in Logs, aber das ist
  kein Ersatz für sorgfältigen Umgang.
- `--no-token` nur für Loopback-Tests verwenden. Niemals einen
  unauthentifizierten Dienst ins Internet stellen.

## Logs und Diagnose

| Datei | Zweck |
|---|---|
| `sdmc:/switch/TegraNova/logs/tegranova.log` | Laufzeit-Log (Start, Modell, Fehler) |
| `sdmc:/switch/TegraNova/diagnostics/report.json` | Hardwarebericht der Diagnose-NRO |
| `sdmc:/switch/TegraNova/benchmarks/latest.json` | letzter Messlauf |

Log-Einträge haben Zeitstempel, Level und Komponente. Beim Melden eines Fehlers
bitte Log, `report.json` und die Modell-Metadaten (Architektur,
Quantisierung, Dateigröße, SHA-256) mitschicken — ohne diese Angaben ist keine
seriöse Analyse möglich.

## Bekannte Einschränkungen dieser Version

- Keine Hardware-Verifikation (kein Gerät verfügbar).
- Keine GPU-Backends; `choose_backend()` wählt immer CPU.
- Kein TLS im Switch-Build: Online-Suche/Downloads funktionieren dort noch
  nicht, offline installierte Modelle schon.
- Kein natives Bild-, Video- oder Diffusionsmodell.
- Kein Hintergrundbetrieb nach dem Beenden der App.
