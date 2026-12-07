// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"

#include "tn/chat.hpp"
#include "tn/fs.hpp"

TEST_CASE(chat_archive_migrates_legacy_and_remembers_active_chat) {
    using namespace tn;
    const auto legacy = ChatSession::create("model.gguf");
    const std::string dir = "build/testdata/archive-" + legacy.id();
    ChatSession transcript = legacy;
    transcript.add("user", "First conversation");
    REQUIRE_OK(transcript.save(fs::join(dir, "session.json")));
    const ChatArchive archive(dir);
    auto imported = archive.restore();
    REQUIRE_OK(imported);
    CHECK_EQ(imported->title(), "First conversation");
    CHECK_EQ(imported->model_path(), "model.gguf");

    auto next = ChatSession::create("");
    next.add("user", "Second conversation");
    REQUIRE_OK(archive.save(next));
    auto active = archive.restore();
    REQUIRE_OK(active);
    CHECK_EQ(active->id(), next.id());
    auto files = archive.list();
    REQUIRE_OK(files);
    CHECK_EQ(files->size(), 2u);
    CHECK(!archive.open("../session.json").ok());
    auto previous = archive.open(imported->id() + ".json");
    REQUIRE_OK(previous);
    CHECK_EQ(previous->history()[0].content, "First conversation");
    CHECK(fs::exists(fs::join(dir, "session.json")));
    const auto active_file = fs::join(dir, "active.txt");
    const auto last_chat = fs::join(dir, next.id() + ".json");
    REQUIRE_OK(fs::rename(active_file, active_file + ".bak"));
    REQUIRE_OK(fs::rename(last_chat, last_chat + ".bak"));
    const auto recovered = archive.restore();
    REQUIRE_OK(recovered);
    CHECK_EQ(recovered->id(), next.id());
    REQUIRE_OK(archive.save(*recovered));

    for (const auto& file : *files) CHECK_OK(fs::remove_file(fs::join(dir, file)));
    CHECK_OK(fs::remove_file(fs::join(dir, "active.txt")));
    CHECK_OK(fs::remove_file(fs::join(dir, "session.json")));
}
