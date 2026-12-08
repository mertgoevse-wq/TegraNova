# TegraNova AI Studio

[English](../README.md)

TegraNova ist eine Homebrew-App für Textinferenz auf einer Nintendo Switch mit Horizon OS und
Atmosphère. Die CPU-Inferenz wurde unter Windows getestet. Die beiden Switch-Programme sind
gebaut und warten auf ihren ersten Lauf auf der Konsole.

1. Kopiere den Ordner `switch/TegraNova` aus dem [Installationspaket](../dist/TegraNova-Switch-v0.1.0.zip)
   auf die SD-Karte. Verwende dafür einen Kartenleser oder einen bereits eingerichteten SD-Massenspeicher.
2. Lege SmolLM2-135M-Instruct Q8_0 unter `switch/TegraNova/models/llm/` ab.
3. Öffne in TegraNova unter Logs mit A die Diagnose. A speichert den Hardwarebericht, Y startet den GPU-Test.
4. Öffne `TegraNova.nro` und teste eine Chatnachricht. Für mehr App-Speicher kannst du das
   vorhandene Homebrew-Menü im Anwendungsmodus starten.

Das Modell nutzt die CPU-Kerne, die Horizon dem Prozess freigibt. Der GPU-Test vergleicht eine
Matrix-Vektor-Rechnung mit der CPU und speichert das Ergebnis als `diagnostics/gpu-probe.json`.
Native GPU-Inferenz sowie Bild- und Videoerzeugung auf der Switch sind offen. Auf Windows
läuft ein separater lokaler Bildgenerator auf der CPU oder im CPU/Vulkan-Hybridmodus.

Im Chat öffnet **Y** eine neue Unterhaltung. **L/R** wechselt zwischen gespeicherten Chats,
**ZL/ZR** scrollt und **X** öffnet die Tastatur. Die App speichert die Verläufe auf der SD-Karte.
GGUF-LoRA-Adapter wählst du im LoRA-Bildschirm. Textdateien in `extensions/` kannst du als
bearbeitbare Promptvorlagen verwenden.

Die [Modellbibliothek und Bildanleitung](MODEL_LIBRARY.md) sowie die [Provider-Anleitung](CLOUD_CHAT.md)
beschreiben den Windows-Begleiter. Weitere Hinweise stehen in der [Installationsanleitung](INSTALL_DE.md),
der [Modell-Anleitung](MODEL_DOWNLOAD_DE.md) und der [Fehlersuche](TROUBLESHOOTING_DE.md).
