// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/ui.hpp"

#include <cstring>

namespace tn {

Lang parse_language(const std::string& code) {
    if (code == "de") return Lang::De;
    if (code == "tr") return Lang::Tr;
    return Lang::En;
}

const char* language_name(Lang lang) {
    if (lang == Lang::De) return "Deutsch";
    if (lang == Lang::Tr) return "Türkçe";
    return "English";
}

const char* translate_ui(Lang lang, const char* english, const char* german) {
    if (lang == Lang::De) return german;
    if (lang != Lang::Tr) return english;
    constexpr struct { const char* english; const char* turkish; } strings[] = {
        {"Dashboard", "Ana sayfa"}, {"Setup", "Kurulum"}, {"Chat", "Sohbet"},
        {"Local chat", "Yerel sohbet"}, {"Cloud Chat", "Bulut sohbeti"},
        {"Images", "Görseller"}, {"Image", "Görsel"}, {"Image Studio", "Görsel stüdyosu"},
        {"Video Studio", "Video stüdyosu"}, {"Audio", "Ses"}, {"Audio Studio", "Ses stüdyosu"},
        {"Tools", "Araçlar"}, {"Tools & Docs", "Araçlar ve Belgeler"},
        {"Connectors", "Bağlayıcılar"}, {"MCP Connectors", "MCP Bağlayıcılar"},
        {"Models", "Modeller"}, {"Installed", "Yüklü modeller"},
        {"Installed Models", "Yüklü modeller"}, {"Download Manager", "İndirme yöneticisi"},
        {"Downloads", "İndirmeler"}, {"Extensions", "Uzantılar"}, {"Settings", "Ayarlar"},
        {"Diagnostics", "Tanılama"}, {"Logs", "Günlükler"}, {"Logs & Diagnostics", "Günlükler ve tanılama"},
        {"Sandbox", "Deneme alanı"}, {"Hardware", "Donanım"}, {"Hardware Center", "Donanım"},
        {"Benchmark Center", "Performans testleri"}, {"Benchmarks", "Performans"},
        {"Exit", "Çıkış"}, {"LIBRARY", "KÜTÜPHANE"}, {"SYSTEM", "SİSTEM"},
        {"Language", "Dil"}, {"A  Change language", "A  Dili değiştir"},
        {"GENERAL", "GENEL"}, {"PERFORMANCE", "PERFORMANS"}, {"LOCAL API", "YEREL API"},
        {"STORAGE", "DEPOLAMA"}, {"Theme", "Tema"}, {"Free space", "Boş alan"},
        {"Set up TegraNova", "TegraNova kurulumu"}, {"Step ", "Adım "},
        {"Copy a local model to SD", "Yerel modeli SD karta kopyala"},
        {"Write your first offline message", "İlk çevrimdışı mesajını yaz"},
        {"Connect an optional provider", "Bir sağlayıcı bağla"},
        {"Bring your images into the studio", "Görsellerini aç"},
        {"L / R   Change step     X   Library     B   Back", "L / R  Adım değiştir    X  Kütüphane    B  Geri"},
        {"A  Open models", "A  Modelleri aç"}, {"A  Open local chat", "A  Yerel sohbeti aç"},
        {"A  Open Cloud Chat", "A  Bulut sohbetini aç"},
        {"A  Open image studio", "A  Görsel stüdyosunu aç"},
        {"A  Installed models", "A  Yüklü modeller"}, {"X  Setup guide", "X  Kurulum rehberi"},
        {"Y  Browse Hugging Face", "Y  Hugging Face modelleri"},
        {"No model loaded", "Model yüklü değil"}, {"Start a conversation", "Sohbet başlat"},
        {"Open the library to download a small GGUF that fits this console.",
         "Konsoluna uygun küçük bir GGUF indirmek için kütüphaneyi aç."},
        {"Device", "Cihaz"}, {"Model memory available", "Model için kullanılabilir bellek"}, {"SD storage", "SD depolama"},
        {"local inference runtime", "yerel model çalıştırma"}, {"CPU runtime ready", "CPU hazır"},
        {"X  Write a message", "X  Mesaj yaz"}, {"Y  New chat", "Y  Yeni sohbet"},
        {"Image gallery", "Görsel galerisi"}, {"Image preview", "Görsel önizleme"},
        {"X  Generate with Nano Banana", "X  Nano Banana ile oluştur"},
        {"X  Search", "X  Ara"}, {"Y  Recommended", "Y  Önerilenler"},
        {"ZL  Refresh", "ZL  Yenile"}, {"L/R  Select    A  Resume", "L/R  Seç    A  Devam et"},
        {"A  Files", "A  Dosyalar"}, {"A  Download", "A  İndir"},
        {"L / R  Select", "L / R  Seç"}, {"B  Back", "B  Geri"},
        {"Starter models", "Başlangıç modelleri"}, {"Search results", "Arama sonuçları"},
        {"No results", "Sonuç yok"}, {"Local image assets", "Yerel görsel dosyaları"},
        {"Press X to search the online library.", "Çevrimiçi kütüphanede aramak için X'e bas."},
        {"No single file with a supported format and digest.", "Uygun biçimde ve doğrulanabilir tek dosya bulunamadı."},
        {"A  Export hardware report", "A  Donanım raporunu kaydet"},
        {"Y  Run GPU probe", "Y  GPU testini çalıştır"}, {"A  Diagnostics", "A  Tanılama"},
        {"X  Edit code", "X  Kodu düzenle"}, {"A  Run Lua", "A  Lua çalıştır"},
        {"Y  Draft with local model", "Y  Yerel modelle kod yaz"},
        {"Output", "Çıktı"}, {"Lua workspace", "Lua çalışma alanı"},
        {"Source stays on SD. The interpreter is offline.", "Kod SD kartta kalır. Yorumlayıcı çevrimdışı çalışır."},
    };
    for (const auto& entry : strings)
        if (std::strcmp(entry.english, english) == 0) return entry.turkish;
    return english;
}

}  // namespace tn
