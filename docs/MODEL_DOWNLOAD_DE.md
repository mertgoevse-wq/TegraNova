# Modelle finden und auf die Switch bringen

TegraNova lädt ausschließlich **GGUF**-Dateien aus
`sdmc:/switch/TegraNova/models/llm/`. Diese Anleitung beschreibt, welche
Modelle auf einer Switch V1 (4 GB gemeinsamer LPDDR4, Cortex-A57 ×4) sinnvoll
sind und wie man sie prüft.

> Alle Größenangaben sind **Näherungen** (gerundet, abhängig von Metadaten und
> Tokenizer). Repository-IDs können sich ändern; vor dem Download im Browser
> prüfen, ob Dateien und Lizenz noch vorhanden sind. TegraNova lädt keine
> Modelle automatisch im Hintergrund und umgeht keine Gated-Zugriffe.

## 1. Empfohlene Modelle (klein → größer)

| Modell | Typische HF-Repo-IDs (GGUF) | Grobe Dateigröße | Einschätzung |
|---|---|---|---|
| SmolLM2 135M Instruct | `HuggingFaceTB/SmolLM2-135M-Instruct` (Original), `bartowski/SmolLM2-135M-Instruct-GGUF` | ~100 MB (Q4_K_M), ~145 MB (Q8_0) | Erstes Testmodell; läuft auch im Applet-Modus plausibel |
| SmolLM2 360M Instruct | `bartowski/SmolLM2-360M-Instruct-GGUF` | ~230 MB (Q4_K_M), ~390 MB (Q8_0) | Guter Kompromiss aus Qualität und Speicher |
| Qwen2.5 0.5B Instruct | `bartowski/Qwen2.5-0.5B-Instruct-GGUF` | ~350 MB (Q4_K_M), ~530 MB (Q8_0) | Mehrsprachig, etwas bessere Antworten |
| Qwen3 0.6B | `unsloth/Qwen3-0.6B-GGUF`, `bartowski/Qwen3-0.6B-GGUF` | ~400 MB (Q4_K_M), ~640 MB (Q8_0) | Neuere Generation; Thinking-Modus kostet viele Tokens |
| TinyLlama 1.1B Chat | `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` | ~640 MB (Q4_K_M) | Älter, aber gut dokumentiert |
| Llama 3.2 1B Instruct | `bartowski/Llama-3.2-1B-Instruct-GGUF` | ~700 MB (Q4_K_M), ~1.1 GB (Q8_0) | Lizenz/Region prüfen (Meta-Bedingungen) |
| Gemma 2 2B IT | `bartowski/gemma-2-2b-it-GGUF` | ~1.6 GB (Q4_K_M) | **Nur Titel-Override**; gated, Zustimmung nötig |

Nicht empfohlen für dieses Release: alles ab ~3 B Parametern, Mixtral/MoE,
Vision-Modelle, Modelle mit unbekannter Architektur. Sie werden vom Loader
abgelehnt oder passen nicht in den Heap.

## 2. Quantisierung wählen

Die Quantisierung bestimmt Größe und Rechenaufwand:

| Format | Bits/Gewicht (ca.) | Empfehlung |
|---|---|---|
| Q8_0 | 8,5 | Beste Qualität für 135M–0.6B; auf A57 gutmütig |
| Q4_K_M | 4,8 | Standard für 1B–2B; kleinste sinnvolle Größe |
| Q6_K | 6,6 | Kompromiss, wenn Q4 zu stark verloren hat |
| Q4_0 / Q5_0 | 4,5 / 5,5 | Ältere Formate, funktionieren, Q4_K_M bevorzugen |
| F16 | 16 | Nur für sehr kleine Modelle; halbiert die Tokens/s nicht, verdoppelt aber den Speicher |

Faustregel für 4 GB RAM: **Q4_K_M** für Modelle ab 0,5 B, **Q8_0** für
135M–360M. Kontext bei 1024 lassen; jeder weitere Kontextblock kostet
KV-Cache.

## 3. Datei auf die SD-Karte legen

1. Modell auf dem PC herunterladen (eine `.gguf`-Datei pro Modell).
2. In `sdmc:/switch/TegraNova/models/llm/` kopieren.
3. Dateinamen ohne Sonderzeichen/Leerzeichen sind am robustesten, z. B.
   `smollm2-135m-instruct-q8_0.gguf`.
4. Switch auswerfen, Karte zurück, App neu starten — die Modellliste wird beim
   Start neu gescannt.

Shards (`...-00001-of-0000N.gguf`) gehören **alle** in denselben Ordner.
TegraNova fügt sie nicht zusammen und lädt keinen Shard allein als Modell.

## 4. Integrität prüfen (PC)

Hugging Face zeigt pro Datei einen SHA-256 („LFS hash“ / Digest). Prüfen:

```bash
# Linux / macOS
shasum -a 256 smollm2-135m-instruct-q8_0.gguf
# Windows (PowerShell)
Get-FileHash .\smollm2-135m-instruct-q8_0.gguf -Algorithm SHA256
```

Stimmt der Hash nicht, ist der Download beschädigt — erneut laden. TegraNova
prüft heruntergeladene Dateien selbst per SHA-256, bevor sie umbenannt werden;
manuell kopierte Dateien werden beim Laden über Größe und GGUF-Header
validiert, nicht per Hash.

Zusätzlich möglich (Desktop-Begleiter):

```bash
tegranova inspect smollm2-135m-instruct-q8_0.gguf
tegranova compat smollm2-135m-instruct-q8_0.gguf
```

`inspect` zeigt Architektur, Quantisierung, Tensoranzahl und Metadaten;
`compat` vergleicht den geschätzten Speicherbedarf mit dem erkannten
Hardwareprofil.

## 5. Suche in der App

Die Screens „Hugging Face Hub“ und „Civitai Hub“ haben eine echte Suche gegen
die dokumentierten APIs. Auf dem Desktop funktioniert sie (WinHTTP);
**im Switch-Build ist TLS derzeit nicht aktiviert** (`TEGRANOVA_WITH_MBEDTLS`
ist nicht gesetzt). Deshalb gilt auf der Konsole:

- Suche/Download: derzeit nicht verfügbar (Netzwerkfehler wird angezeigt,
  keine simulierte Ergebnisliste).
- Offline installierte Modelle: voll funktionsfähig.

Für Gated-Modelle (z. B. Gemma) ist ein Hugging-Face-Token nötig. Tokens
werden in `config/credentials.json` im Klartext gespeichert — die App sagt das
auch so. Auf einer SD-Karte gibt es keinen sicheren Schlüsselspeicher; wer das
nicht akzeptiert, sollte keine Tokens hinterlegen und Modelle manuell kopieren.

## 6. Lizenz beachten

Jedes Modell hat eigene Bedingungen (Llama-, Gemma-, Qwen-, Apache-2.0-Lizenzen
usw.). Die Lizenz steht auf der HF-Modellseite und in den GGUF-Metadaten.
TegraNova zeigt sie an, ersetzt aber keine Prüfung durch den Nutzer.
Weiterverbreitung des Modells ist oft eingeschränkt.
